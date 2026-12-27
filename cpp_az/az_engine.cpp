// Alphalcazar AlphaZero Engine: C++17 PUCT MCTS + Batched Apple Accelerate (AMX) Residual Net
// 100% pure self-play / neural search — ZERO hand-crafted heuristics, ZERO minimax in training.

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace az {

// -----------------------------------------------------------------------------
// Constants (exact match to rl/fast_board.py & rl/encoding.py)
// -----------------------------------------------------------------------------
constexpr int MAX_TURNS = 55;
constexpr int ACTION_DIM = 60;   // 12 perimeter tiles * 5 piece types
constexpr int N_CELLS = 21;
constexpr int N_CH = 14;
constexpr int N_LINES = 8;
constexpr int N_LINE_CH = 4;
constexpr int N_GLOBAL = 13;
constexpr int PROJ_DIM = N_CELLS * N_CH + N_LINES * N_LINE_CH; // 326
constexpr int BASE_FEAT_DIM = PROJ_DIM + N_GLOBAL;             // 339
constexpr int FEAT_DIM = BASE_FEAT_DIM + PROJ_DIM;             // 665 (current board + official 1-step movement projection)
constexpr float LEAKY_ALPHA = 0.05f;

// Canonical 12 perimeter cells in (x, y) order: x in 0..4, y in 0..4
constexpr int PERIM_CELLS[12] = {1, 2, 3, 5, 9, 10, 14, 15, 19, 21, 22, 23};

// 21 valid cells (5x5 minus corners 0, 4, 20, 24)
constexpr int VALID_CELLS[21] = {
    1, 2, 3,
    5, 6, 7, 8, 9,
    10, 11, 12, 13, 14,
    15, 16, 17, 18, 19,
    21, 22, 23
};

constexpr bool IS_PERIM[25] = {
    false, true,  true,  true,  false,
    true,  false, false, false, true,
    true,  false, false, false, true,
    true,  false, false, false, true,
    false, true,  true,  true,  false
};

// Directions: 0=north(0,+1), 1=south(0,-1), 2=east(+1,0), 3=west(-1,0)
constexpr int DIR_DX[4] = {0, 0, 1, -1};
constexpr int DIR_DY[4] = {1, -1, 0, 0};

// Legal placement direction for each cell (valid for perimeter cells)
constexpr int PERIM_DIR[25] = {
    0, 2, 2, 2, 0,
    0, 0, 0, 0, 1,
    0, 0, 0, 0, 1,
    0, 0, 0, 0, 1,
    0, 3, 3, 3, 0
};

constexpr int WIN_LINES[8][3] = {
    {6, 7, 8}, {11, 12, 13}, {16, 17, 18},
    {6, 11, 16}, {7, 12, 17}, {8, 13, 18},
    {6, 12, 18}, {8, 12, 16}
};

// Precomputed next cell table: NEXT_CELL[cell * 4 + dir] -> cell or -1
struct LookupTables {
    int8_t next_cell[100];
    LookupTables() {
        for (int i = 0; i < 100; ++i) next_cell[i] = -1;
        for (int c : VALID_CELLS) {
            int x = c / 5, y = c % 5;
            for (int d = 0; d < 4; ++d) {
                int nx = x + DIR_DX[d], ny = y + DIR_DY[d];
                if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) {
                    int nc = nx * 5 + ny;
                    if (nc != 0 && nc != 4 && nc != 20 && nc != 24) {
                        next_cell[c * 4 + d] = static_cast<int8_t>(nc);
                    }
                }
            }
        }
    }
};
static const LookupTables g_tables;

inline uint8_t pack_piece(int owner_id, int ptype, int dir_idx) {
    return static_cast<uint8_t>(((owner_id == 1 ? 0 : 1) << 5) | (ptype << 2) | dir_idx);
}

// -----------------------------------------------------------------------------
// FastBoard (100% exact rules of Alphalcazar)
// -----------------------------------------------------------------------------
struct FastBoard {
    uint8_t cells[25];
    uint8_t starting_pid;      // 1 or 2
    uint8_t first_move_exec;   // 0 or 1
    int16_t turns;

    void reset() {
        std::memset(cells, 0, sizeof(cells));
        starting_pid = 1;
        first_move_exec = 0;
        turns = 0;
    }

    inline uint8_t active_player() const {
        return first_move_exec ? static_cast<uint8_t>(3 - starting_pid) : starting_pid;
    }

    int get_legal_actions(uint8_t pid, uint8_t* out_actions) const {
        const uint8_t ob = (pid == 1) ? 0 : 1;
        uint8_t on_board = 0;
        for (int c : VALID_CELLS) {
            uint8_t v = cells[c];
            if (v && ((v >> 5) == ob)) {
                on_board |= static_cast<uint8_t>(1 << ((v >> 2) & 7));
            }
        }
        uint8_t avail[5];
        int n_avail = 0;
        for (int pt = 1; pt <= 5; ++pt) {
            if (!(on_board & (1 << pt))) {
                avail[n_avail++] = static_cast<uint8_t>(pt - 1);
            }
        }
        if (n_avail == 0) return 0;
        int cnt = 0;
        for (int pi = 0; pi < 12; ++pi) {
            if (cells[PERIM_CELLS[pi]] == 0) {
                uint8_t base = static_cast<uint8_t>(pi * 5);
                for (int j = 0; j < n_avail; ++j) {
                    out_actions[cnt++] = static_cast<uint8_t>(base + avail[j]);
                }
            }
        }
        return cnt;
    }

    void execute_movements() {
        const uint8_t start_bit = (starting_pid == 1) ? 0 : 1;
        int8_t loc[10];
        for (int i = 0; i < 10; ++i) loc[i] = -1;

        uint8_t order_key[10];
        uint8_t order_idx[10];
        int n_pieces = 0;
        for (int c : VALID_CELLS) {
            uint8_t v = cells[c];
            if (v) {
                uint8_t ob = v >> 5;
                uint8_t pt = (v >> 2) & 7;
                uint8_t pid_idx = static_cast<uint8_t>(ob * 5 + (pt - 1));
                loc[pid_idx] = static_cast<int8_t>(c);
                order_key[n_pieces] = static_cast<uint8_t>((pt << 1) | (ob == start_bit ? 0 : 1));
                order_idx[n_pieces] = pid_idx;
                ++n_pieces;
            }
        }
        // Small insertion sort (n_pieces <= 10)
        for (int i = 1; i < n_pieces; ++i) {
            uint8_t k = order_key[i];
            uint8_t id = order_idx[i];
            int j = i - 1;
            while (j >= 0 && order_key[j] > k) {
                order_key[j + 1] = order_key[j];
                order_idx[j + 1] = order_idx[j];
                --j;
            }
            order_key[j + 1] = k;
            order_idx[j + 1] = id;
        }

        for (int i = 0; i < n_pieces; ++i) {
            uint8_t pid_idx = order_idx[i];
            int c = loc[pid_idx];
            if (c < 0) continue;
            uint8_t v = cells[c];
            if (v == 0) continue;
            uint8_t pt = (v >> 2) & 7;
            uint8_t d = v & 3;
            int tc = g_tables.next_cell[(c << 2) | d];
            uint8_t tv = cells[tc];

            if (tv == 0) {
                cells[c] = 0;
                if (IS_PERIM[tc]) {
                    loc[pid_idx] = -1;
                } else {
                    cells[tc] = v;
                    loc[pid_idx] = static_cast<int8_t>(tc);
                }
            } else if (pt == 4) {
                // Bulldozer chain push
                int8_t chain_src[6];
                int8_t chain_dst[6];
                int clen = 0;
                int sc = c;
                int ntc = tc;
                while (cells[sc] != 0) {
                    chain_src[clen] = static_cast<int8_t>(sc);
                    chain_dst[clen] = static_cast<int8_t>(ntc);
                    ++clen;
                    sc = ntc;
                    if (sc < 0) break;
                    ntc = g_tables.next_cell[(sc << 2) | d];
                    if (ntc < 0 && cells[sc] != 0) {
                        chain_src[clen] = static_cast<int8_t>(sc);
                        chain_dst[clen] = -1;
                        ++clen;
                        break;
                    }
                }
                for (int k = clen - 1; k >= 0; --k) {
                    int src = chain_src[k];
                    int dst = chain_dst[k];
                    uint8_t sv = cells[src];
                    if (sv == 0) continue;
                    uint8_t s_idx = static_cast<uint8_t>((sv >> 5) * 5 + (((sv >> 2) & 7) - 1));
                    cells[src] = 0;
                    if (dst < 0 || IS_PERIM[dst]) {
                        loc[s_idx] = -1;
                    } else {
                        cells[dst] = sv;
                        loc[s_idx] = static_cast<int8_t>(dst);
                    }
                }
            } else if (((tv >> 2) & 7) == 1 && pt != 1) {
                // Piece 1 pushable by non-1
                int ptc = g_tables.next_cell[(tc << 2) | d];
                if (ptc < 0 || cells[ptc] == 0) {
                    uint8_t t_idx = static_cast<uint8_t>((tv >> 5) * 5 + (((tv >> 2) & 7) - 1));
                    cells[tc] = 0;
                    if (ptc < 0 || IS_PERIM[ptc]) {
                        loc[t_idx] = -1;
                    } else {
                        cells[ptc] = tv;
                        loc[t_idx] = static_cast<int8_t>(ptc);
                    }
                    cells[c] = 0;
                    if (IS_PERIM[tc]) {
                        loc[pid_idx] = -1;
                    } else {
                        cells[tc] = v;
                        loc[pid_idx] = static_cast<int8_t>(tc);
                    }
                } else if (IS_PERIM[c]) {
                    cells[c] = 0;
                    loc[pid_idx] = -1;
                }
            } else if (IS_PERIM[c]) {
                cells[c] = 0;
                loc[pid_idx] = -1;
            }
        }
    }

    // Returns 1 (P1 wins), 2 (P2 wins), 0 (none)
    int check_winner() const {
        bool p1_win = false, p2_win = false;
        for (int li = 0; li < 8; ++li) {
            uint8_t va = cells[WIN_LINES[li][0]];
            uint8_t vb = cells[WIN_LINES[li][1]];
            uint8_t vc = cells[WIN_LINES[li][2]];
            if (va && vb && vc) {
                uint8_t oa = va >> 5;
                if (oa == (vb >> 5) && oa == (vc >> 5)) {
                    if (oa == 0) p1_win = true;
                    else p2_win = true;
                }
            }
        }
        if (p1_win && !p2_win) return 1;
        if (p2_win && !p1_win) return 2;
        return 0;
    }

    // Advance half-turn; returns -2 (continues), 0 (draw), 1 (P1 wins), 2 (P2 wins)
    int advance_half_turn() {
        if (!first_move_exec) {
            first_move_exec = 1;
            return -2;
        }
        execute_movements();
        turns += 1;
        starting_pid = static_cast<uint8_t>(3 - starting_pid);
        first_move_exec = 0;
        int w = check_winner();
        if (w != 0) return w;
        if (turns >= MAX_TURNS) return 0;
        return -2;
    }

    // Apply action (0..59) for current active_player(), and auto-pass any forced 0-move turns.
    // Returns -2 (continues), 0 (draw), 1 (P1 wins), 2 (P2 wins)
    int step_action(uint8_t action) {
        int pi = action / 5;
        int pt = (action % 5) + 1;
        int cell = PERIM_CELLS[pi];
        cells[cell] = pack_piece(active_player(), pt, PERIM_DIR[cell]);
        int res = advance_half_turn();
        // Auto-pass if next active player has all 5 pieces on board (0 legal moves)
        uint8_t tmp[ACTION_DIM];
        while (res == -2 && get_legal_actions(active_player(), tmp) == 0) {
            res = advance_half_turn();
        }
        return res;
    }

    // 64-bit canonical hash for transposition caching (cells + crown + half-turn)
    uint64_t hash_state() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix((static_cast<uint64_t>(starting_pid) << 8) | first_move_exec);
        for (int c : VALID_CELLS) {
            uint8_t v = cells[c];
            if (v) mix((static_cast<uint64_t>(c) << 8) | v);
        }
        return h;
    }

    // Helper: encode cells (21*14) + win lines (8*4) = 326 floats from `my_bit`'s perspective
    void encode_spatial_326(float* out, uint8_t my_bit, uint8_t* out_my_on, uint8_t* out_opp_on) const {
        uint8_t my_on = 0, opp_on = 0;
        for (int idx = 0; idx < N_CELLS; ++idx) {
            uint8_t v = cells[VALID_CELLS[idx]];
            if (v) {
                int base = idx * N_CH;
                uint8_t ob = v >> 5;
                uint8_t pt = (v >> 2) & 7;
                uint8_t d = v & 3;
                if (ob == my_bit) {
                    out[base + (pt - 1)] = 1.0f;
                    my_on |= static_cast<uint8_t>(1 << pt);
                } else {
                    out[base + 5 + (pt - 1)] = 1.0f;
                    opp_on |= static_cast<uint8_t>(1 << pt);
                }
                out[base + 10 + d] = 1.0f;
            }
        }
        const int lbase = N_CELLS * N_CH;
        for (int li = 0; li < N_LINES; ++li) {
            int mc = 0, oc = 0;
            for (int k = 0; k < 3; ++k) {
                uint8_t v = cells[WIN_LINES[li][k]];
                if (v) {
                    if ((v >> 5) == my_bit) ++mc;
                    else ++oc;
                }
            }
            int off = lbase + li * N_LINE_CH;
            out[off] = mc * (1.0f / 3.0f);
            out[off + 1] = oc * (1.0f / 3.0f);
            if (mc == 2 && oc == 0) out[off + 2] = 1.0f;
            else if (oc == 2 && mc == 0) out[off + 3] = 1.0f;
        }
        if (out_my_on) *out_my_on = my_on;
        if (out_opp_on) *out_opp_on = opp_on;
    }

    // Encode from active_player()'s perspective into out[FEAT_DIM] (665 floats):
    // [0..338] current board + lines + globals; [339..664] official-rule 1-step movement projection
    void encode(float* out) const {
        std::memset(out, 0, sizeof(float) * FEAT_DIM);
        const uint8_t me = active_player();
        const uint8_t my_bit = (me == 1) ? 0 : 1;
        uint8_t my_on = 0, opp_on = 0;

        encode_spatial_326(out, my_bit, &my_on, &opp_on);

        const int g = PROJ_DIM;
        for (int pt = 1; pt <= 5; ++pt) {
            if (!(my_on & (1 << pt))) out[g + (pt - 1)] = 1.0f;
            if (!(opp_on & (1 << pt))) out[g + 5 + (pt - 1)] = 1.0f;
        }
        out[g + 10] = (starting_pid == me) ? 1.0f : 0.0f;
        out[g + 11] = first_move_exec ? 1.0f : 0.0f;
        out[g + 12] = std::min(static_cast<float>(turns) / static_cast<float>(MAX_TURNS), 1.0f);

        // Official movement-rule projection: where pieces currently on the board move next
        FastBoard proj = *this;
        proj.execute_movements();
        proj.encode_spatial_326(out + BASE_FEAT_DIM, my_bit, nullptr, nullptr);
    }
};

// -----------------------------------------------------------------------------
// Residual Policy + Value Network (Apple Accelerate cblas_sgemm)
// -----------------------------------------------------------------------------
struct ResBlockWeights {
    std::vector<float> W1, b1, ln1_w, ln1_b;
    std::vector<float> W2, b2, ln2_w, ln2_b;
};

struct NetWeights {
    int hidden = 256;
    int num_blocks = 3;
    std::vector<float> stem_W, stem_b, stem_ln_w, stem_ln_b;
    std::vector<ResBlockWeights> blocks;
    std::vector<float> pol_W, pol_b;
    std::vector<float> val_W, val_b;
};

struct NetScratch {
    std::vector<float> h, r, tmp;
    void ensure(int B, int H) {
        size_t need = static_cast<size_t>(B) * static_cast<size_t>(H);
        if (h.size() < need) {
            h.resize(need);
            r.resize(need);
            tmp.resize(need);
        }
    }
};

inline void add_bias_ln_lrelu(float* x, int B, int H, const float* bias, const float* ln_w, const float* ln_b, bool apply_lrelu) {
    constexpr float eps = 1e-5f;
    for (int b = 0; b < B; ++b) {
        float* row = x + b * H;
        float mean = 0.0f;
        for (int i = 0; i < H; ++i) {
            row[i] += bias[i];
            mean += row[i];
        }
        mean /= static_cast<float>(H);
        float var = 0.0f;
        for (int i = 0; i < H; ++i) {
            float d = row[i] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(H) + eps);
        if (apply_lrelu) {
            for (int i = 0; i < H; ++i) {
                float v = (row[i] - mean) * inv_std * ln_w[i] + ln_b[i];
                row[i] = (v > 0.0f) ? v : (LEAKY_ALPHA * v);
            }
        } else {
            for (int i = 0; i < H; ++i) {
                row[i] = (row[i] - mean) * inv_std * ln_w[i] + ln_b[i];
            }
        }
    }
}

void net_forward(
    const NetWeights& w,
    const float* X,      // [B, FEAT_DIM]
    int B,
    float* out_logits,   // [B, ACTION_DIM]
    float* out_values,   // [B]
    NetScratch& sc
) {
    if (B <= 0) return;
    const int H = w.hidden;
    sc.ensure(B, H);
    float* h = sc.h.data();
    float* r = sc.r.data();
    float* tmp = sc.tmp.data();

    // Stem: [B, 339] @ [339, H]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                B, H, FEAT_DIM, 1.0f, X, FEAT_DIM, w.stem_W.data(), H, 0.0f, h, H);
    add_bias_ln_lrelu(h, B, H, w.stem_b.data(), w.stem_ln_w.data(), w.stem_ln_b.data(), true);

    // Residual blocks
    for (int bi = 0; bi < w.num_blocks; ++bi) {
        const auto& blk = w.blocks[bi];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    B, H, H, 1.0f, h, H, blk.W1.data(), H, 0.0f, r, H);
        add_bias_ln_lrelu(r, B, H, blk.b1.data(), blk.ln1_w.data(), blk.ln1_b.data(), true);

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    B, H, H, 1.0f, r, H, blk.W2.data(), H, 0.0f, tmp, H);
        add_bias_ln_lrelu(tmp, B, H, blk.b2.data(), blk.ln2_w.data(), blk.ln2_b.data(), false);

        const int total = B * H;
        for (int i = 0; i < total; ++i) {
            float v = h[i] + tmp[i];
            h[i] = (v > 0.0f) ? v : (LEAKY_ALPHA * v);
        }
    }

    // Policy head: [B, H] @ [H, 60]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                B, ACTION_DIM, H, 1.0f, h, H, w.pol_W.data(), ACTION_DIM, 0.0f, out_logits, ACTION_DIM);
    for (int b = 0; b < B; ++b) {
        float* row = out_logits + b * ACTION_DIM;
        for (int a = 0; a < ACTION_DIM; ++a) row[a] += w.pol_b[a];
    }

    // Value head: [B, H] @ [H, 1] -> tanh
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                B, 1, H, 1.0f, h, H, w.val_W.data(), 1, 0.0f, out_values, 1);
    const float vb = w.val_b[0];
    for (int b = 0; b < B; ++b) {
        out_values[b] = std::tanh(out_values[b] + vb);
    }
}

static std::mutex g_weights_mutex;
static std::shared_ptr<const NetWeights> g_weights;

std::shared_ptr<const NetWeights> get_weights() {
    std::lock_guard<std::mutex> lk(g_weights_mutex);
    return g_weights;
}

// -----------------------------------------------------------------------------
// Compact Arena PUCT MCTS + Exact MCTS-Solver (Winands et al. 2008)
// -----------------------------------------------------------------------------
struct MCTSNode {
    int32_t first_child = -1;
    int32_t visits = 0;
    float prior = 0.0f;
    float value_sum = 0.0f;
    int16_t num_children = 0;
    uint8_t action = 0;
    uint8_t player = 1;       // active_player() at this node
    int8_t terminal = -2;     // -2=non-terminal, -1/0/+1 from THIS node's player perspective
    int8_t proven = 0;        // 0=unproven, +1=proven win for `player`, -1=proven loss for `player`
    uint8_t expanded = 0;
};

struct MCTSTree {
    std::vector<MCTSNode> nodes;
    FastBoard root_board;

    void reset(const FastBoard& board, int reserve_nodes = 4096) {
        nodes.clear();
        if (static_cast<int>(nodes.capacity()) < reserve_nodes) {
            nodes.reserve(reserve_nodes);
        }
        root_board = board;
        MCTSNode root;
        root.player = board.active_player();
        root.terminal = -2;
        root.proven = 0;
        nodes.push_back(root);
    }

    inline int8_t child_proven_for(const MCTSNode& parent, const MCTSNode& ch) const {
        if (ch.proven == 0) return 0;
        return (ch.player == parent.player) ? ch.proven : static_cast<int8_t>(-ch.proven);
    }

    // Recompute proven status of node `nid` from its expanded children.
    void update_proven(int32_t nid) {
        MCTSNode& p = nodes[nid];
        if (p.proven != 0 || !p.expanded || p.num_children == 0) return;
        bool all_loss = true;
        const int32_t end_ch = p.first_child + p.num_children;
        for (int32_t ci = p.first_child; ci < end_ch; ++ci) {
            int8_t cp = child_proven_for(p, nodes[ci]);
            if (cp == 1) {
                p.proven = 1;
                return;
            }
            if (cp != -1) {
                all_loss = false;
            }
        }
        if (all_loss) {
            p.proven = -1;
        }
    }

    // Expand node `nid` using its board state and NN logits.
    // Returns number of children created.
    int expand(int32_t nid, const FastBoard& board, const float* logits) {
        if (nodes[nid].expanded) return nodes[nid].num_children;
        uint8_t legal[ACTION_DIM];
        int n_legal = board.get_legal_actions(board.active_player(), legal);
        if (n_legal == 0) {
            nodes[nid].expanded = 1;
            nodes[nid].num_children = 0;
            return 0;
        }

        // Masked softmax over legal actions
        float max_l = -1e30f;
        for (int i = 0; i < n_legal; ++i) {
            float l = logits[legal[i]];
            if (l > max_l) max_l = l;
        }
        float probs[ACTION_DIM];
        float sum_e = 0.0f;
        for (int i = 0; i < n_legal; ++i) {
            float e = std::exp(logits[legal[i]] - max_l);
            probs[i] = e;
            sum_e += e;
        }
        float inv_s = (sum_e > 1e-12f) ? (1.0f / sum_e) : (1.0f / static_cast<float>(n_legal));

        int32_t fc = static_cast<int32_t>(nodes.size());
        nodes[nid].first_child = fc;
        nodes[nid].num_children = static_cast<int16_t>(n_legal);
        nodes[nid].expanded = 1;

        for (int i = 0; i < n_legal; ++i) {
            MCTSNode ch;
            ch.action = legal[i];
            ch.prior = probs[i] * inv_s;
            FastBoard child_b = board;
            int res = child_b.step_action(legal[i]);
            ch.player = child_b.active_player();
            if (res == -2) {
                ch.terminal = -2;
                ch.proven = 0;
            } else if (res == 0) {
                ch.terminal = 0;
                ch.proven = 0;
            } else {
                // Terminal value from child.player's perspective
                ch.terminal = (res == ch.player) ? 1 : -1;
                ch.proven = ch.terminal;
            }
            nodes.push_back(ch);
        }
        update_proven(nid);
        return n_legal;
    }

    void add_dirichlet_noise(std::mt19937& rng, float alpha, float eps) {
        int nc = nodes[0].num_children;
        if (nc <= 1 || eps <= 0.0f) return;
        std::gamma_distribution<float> gamma_dist(alpha, 1.0f);
        float noise[ACTION_DIM];
        float sum = 0.0f;
        for (int i = 0; i < nc; ++i) {
            noise[i] = std::max(1e-6f, gamma_dist(rng));
            sum += noise[i];
        }
        float inv = 1.0f / sum;
        int fc = nodes[0].first_child;
        for (int i = 0; i < nc; ++i) {
            nodes[fc + i].prior = (1.0f - eps) * nodes[fc + i].prior + eps * (noise[i] * inv);
        }
    }

    // Select a leaf from root using PUCT + MCTS-Solver; fills `path` and `leaf_board`.
    int32_t select_leaf(float c_puct, float fpu_reduction, std::vector<int32_t>& path, FastBoard& leaf_board) const {
        path.clear();
        int32_t cur = 0;
        leaf_board = root_board;
        path.push_back(cur);

        while (nodes[cur].expanded && nodes[cur].num_children > 0 && nodes[cur].terminal == -2 && nodes[cur].proven == 0) {
            const MCTSNode& p = nodes[cur];
            const float sqrt_n = std::sqrt(static_cast<float>(std::max(1, p.visits)));
            const float parent_q = (p.visits > 0) ? (p.value_sum / static_cast<float>(p.visits)) : 0.0f;
            const float fpu = (cur == 0) ? parent_q : (parent_q - fpu_reduction);

            int32_t best_ch = p.first_child;
            float best_score = -1e30f;
            const int32_t end_ch = p.first_child + p.num_children;
            for (int32_t ci = p.first_child; ci < end_ch; ++ci) {
                const MCTSNode& ch = nodes[ci];
                int8_t cp = child_proven_for(p, ch);
                float sc;
                if (cp == 1) {
                    sc = 1e6f + ch.prior;
                } else if (cp == -1) {
                    // Never waste visits on a proven losing move unless all moves are proven losses
                    sc = -1e6f + ch.prior;
                } else {
                    float q;
                    if (ch.visits > 0) {
                        q = ch.value_sum / static_cast<float>(ch.visits);
                        if (ch.player != p.player) q = -q;
                    } else {
                        q = fpu;
                    }
                    float u = c_puct * ch.prior * sqrt_n / (1.0f + static_cast<float>(ch.visits));
                    sc = q + u;
                }
                if (sc > best_score) {
                    best_score = sc;
                    best_ch = ci;
                }
            }
            cur = best_ch;
            leaf_board.step_action(nodes[cur].action);
            path.push_back(cur);
        }
        return cur;
    }

    // Backpropagate leaf value `v_leaf` (from leaf.player's perspective) AND proven win/loss status.
    void backup(const std::vector<int32_t>& path, float v_leaf) {
        // First propagate exact MCTS-Solver proven status bottom-up
        if (path.size() >= 2) {
            for (int i = static_cast<int>(path.size()) - 2; i >= 0; --i) {
                int32_t pnid = path[i];
                int8_t before = nodes[pnid].proven;
                update_proven(pnid);
                if (nodes[pnid].proven == before) break;
            }
        }
        const int32_t leaf_id = path.back();
        const uint8_t leaf_player = nodes[leaf_id].player;
        const float eff_v = (nodes[leaf_id].proven != 0) ? static_cast<float>(nodes[leaf_id].proven) : v_leaf;
        for (int32_t nid : path) {
            MCTSNode& u = nodes[nid];
            u.visits += 1;
            u.value_sum += (u.player == leaf_player) ? eff_v : -eff_v;
        }
    }

    // Extract normalized visit distribution over ACTION_DIM (60) respecting MCTS-Solver proofs
    void get_policy(float* out_pi) const {
        std::memset(out_pi, 0, sizeof(float) * ACTION_DIM);
        const MCTSNode& root = nodes[0];
        if (!root.expanded || root.num_children == 0) return;

        // If proven winning root moves exist, concentrate policy target strictly on them!
        int n_win = 0;
        for (int i = 0; i < root.num_children; ++i) {
            if (child_proven_for(root, nodes[root.first_child + i]) == 1) ++n_win;
        }
        if (n_win > 0) {
            float w = 1.0f / static_cast<float>(n_win);
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.first_child + i];
                if (child_proven_for(root, ch) == 1) out_pi[ch.action] = w;
            }
            return;
        }

        // Otherwise exclude proven-loss moves (unless all moves are proven losses)
        bool has_non_loss = false;
        for (int i = 0; i < root.num_children; ++i) {
            if (child_proven_for(root, nodes[root.first_child + i]) != -1) {
                has_non_loss = true;
                break;
            }
        }

        float sum = 0.0f;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.first_child + i];
            if (has_non_loss && child_proven_for(root, ch) == -1) continue;
            sum += static_cast<float>(ch.visits);
        }
        if (sum <= 0.0f) {
            int cnt = 0;
            for (int i = 0; i < root.num_children; ++i) {
                if (!has_non_loss || child_proven_for(root, nodes[root.first_child + i]) != -1) ++cnt;
            }
            float u = 1.0f / static_cast<float>(std::max(1, cnt));
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.first_child + i];
                if (!has_non_loss || child_proven_for(root, ch) != -1) out_pi[ch.action] = u;
            }
            return;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.first_child + i];
            if (has_non_loss && child_proven_for(root, ch) == -1) continue;
            out_pi[ch.action] = static_cast<float>(ch.visits) * inv;
        }
    }

    uint8_t sample_action(float temperature, std::mt19937& rng) const {
        const MCTSNode& root = nodes[0];
        if (root.num_children == 0) return 0;

        // Proven win at root -> always pick a proven winning move!
        int win_indices[ACTION_DIM];
        int n_win = 0;
        bool has_non_loss = false;
        for (int i = 0; i < root.num_children; ++i) {
            int8_t cp = child_proven_for(root, nodes[root.first_child + i]);
            if (cp == 1) win_indices[n_win++] = i;
            if (cp != -1) has_non_loss = true;
        }
        if (n_win > 0) {
            int pick = (n_win == 1) ? win_indices[0] : win_indices[rng() % n_win];
            return nodes[root.first_child + pick].action;
        }

        if (temperature <= 1e-3f) {
            int best_i = -1;
            int best_v = -1;
            float best_q = -1e9f;
            for (int i = 0; i < root.num_children; ++i) {
                const MCTSNode& ch = nodes[root.first_child + i];
                if (has_non_loss && child_proven_for(root, ch) == -1) continue;
                int v = ch.visits;
                float q = (v > 0) ? (ch.value_sum / static_cast<float>(v)) : -1.0f;
                if (ch.player != root.player) q = -q;
                if (v > best_v || (v == best_v && q > best_q)) {
                    best_v = v;
                    best_q = q;
                    best_i = i;
                }
            }
            if (best_i < 0) best_i = 0;
            return nodes[root.first_child + best_i].action;
        }

        float weights[ACTION_DIM];
        float max_w = 0.0f;
        float inv_t = 1.0f / temperature;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.first_child + i];
            float v = (has_non_loss && child_proven_for(root, ch) == -1) ? 0.0f : static_cast<float>(ch.visits);
            weights[i] = v;
            if (v > max_w) max_w = v;
        }
        float sum = 0.0f;
        for (int i = 0; i < root.num_children; ++i) {
            const MCTSNode& ch = nodes[root.first_child + i];
            if (has_non_loss && child_proven_for(root, ch) == -1) {
                weights[i] = 0.0f;
                continue;
            }
            float w = (max_w > 0.0f) ? std::pow(weights[i] / max_w, inv_t) : 1.0f;
            weights[i] = w;
            sum += w;
        }
        if (sum <= 0.0f) return nodes[root.first_child].action;
        std::uniform_real_distribution<float> dist(0.0f, sum);
        float r = dist(rng);
        float acc = 0.0f;
        for (int i = 0; i < root.num_children; ++i) {
            acc += weights[i];
            if (r <= acc) return nodes[root.first_child + i].action;
        }
        return nodes[root.first_child + root.num_children - 1].action;
    }
};

// -----------------------------------------------------------------------------
// Batched Self-Play Worker (lockstep G concurrent games per C++ thread!)
// -----------------------------------------------------------------------------
struct SampleRec {
    float state[FEAT_DIM];
    float policy[ACTION_DIM];
    float pol_weight;
    uint8_t player;
    uint8_t has_root_q;
    float root_q;
    float value;
};

struct GameSlot {
    FastBoard board;
    MCTSTree tree;
    std::vector<SampleRec> history;
    int ply = 0;
    int target_sims = 0;
    int done_sims = 0;
    bool is_full_search = true;
    bool is_random_open = false;
    bool root_expanded = false;
    bool active = false;
};

void selfplay_worker_fn(
    const NetWeights* w,
    int games_to_play,
    int batch_games,
    int sims_full,
    int sims_fast,
    float full_prob,
    float c_puct,
    float dir_alpha,
    float dir_eps,
    int temp_plies,
    float temp_late,
    float draw_value,
    uint32_t seed,
    std::vector<SampleRec>* out_samples,
    int* out_p1_wins,
    int* out_p2_wins,
    int* out_draws,
    int* out_total_turns
) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    const int G = std::min(batch_games, std::max(1, games_to_play));
    std::vector<GameSlot> slots(G);
    int games_started = 0;
    int games_finished = 0;

    auto start_move_search = [&](GameSlot& s) {
        s.tree.reset(s.board, sims_full * 40 + 64);
        s.done_sims = 0;
        s.root_expanded = false;
        s.is_full_search = (sims_fast <= 0) || (u01(rng) < full_prob);
        s.target_sims = s.is_full_search ? sims_full : sims_fast;
    };

    auto start_new_game = [&](GameSlot& s) -> bool {
        if (games_started >= games_to_play) {
            s.active = false;
            return false;
        }
        ++games_started;
        s.board.reset();
        s.history.clear();
        s.ply = 0;
        s.is_random_open = (u01(rng) < 0.50f);
        if (s.is_random_open) {
            // Play 1..4 random legal opening plies so self-play covers diverse midgame boards
            // and never collapses onto a single opening trap.
            int n_open = 1 + static_cast<int>(rng() % 4);
            uint8_t legal[ACTION_DIM];
            for (int k = 0; k < n_open; ++k) {
                int nl = s.board.get_legal_actions(s.board.active_player(), legal);
                if (nl == 0) break;
                int res = s.board.step_action(legal[rng() % nl]);
                if (res != -2) {
                    s.board.reset();
                    s.is_random_open = false;
                    break;
                }
            }
        }
        s.active = true;
        start_move_search(s);
        return true;
    };

    for (int i = 0; i < G; ++i) start_new_game(slots[i]);

    // Batched NN buffers
    std::vector<float> batch_X(G * FEAT_DIM);
    std::vector<float> batch_logits(G * ACTION_DIM);
    std::vector<float> batch_vals(G);
    NetScratch scratch;

    std::vector<int> eval_slots;
    std::vector<int32_t> eval_leaf_ids;
    std::vector<std::vector<int32_t>> paths(G);
    std::vector<FastBoard> leaf_boards(G);

    eval_slots.reserve(G);
    eval_leaf_ids.reserve(G);

    int p1w = 0, p2w = 0, drw = 0, tsum = 0;

    while (games_finished < games_to_play) {
        eval_slots.clear();
        eval_leaf_ids.clear();

        // 1. Collect one leaf per active slot
        for (int i = 0; i < G; ++i) {
            GameSlot& s = slots[i];
            if (!s.active) continue;

            if (!s.root_expanded) {
                // Evaluate and expand root first
                int bidx = static_cast<int>(eval_slots.size());
                s.board.encode(batch_X.data() + bidx * FEAT_DIM);
                eval_slots.push_back(i);
                eval_leaf_ids.push_back(0);
                paths[i].clear();
                paths[i].push_back(0);
                leaf_boards[i] = s.board;
                continue;
            }

            // Select leaf
            int32_t leaf = s.tree.select_leaf(c_puct, 0.25f, paths[i], leaf_boards[i]);
            if (s.tree.nodes[leaf].terminal != -2 || s.tree.nodes[leaf].proven != 0) {
                float tv = (s.tree.nodes[leaf].proven != 0)
                         ? static_cast<float>(s.tree.nodes[leaf].proven)
                         : static_cast<float>(s.tree.nodes[leaf].terminal);
                s.tree.backup(paths[i], tv);
                s.done_sims += 1;
            } else {
                int bidx = static_cast<int>(eval_slots.size());
                leaf_boards[i].encode(batch_X.data() + bidx * FEAT_DIM);
                eval_slots.push_back(i);
                eval_leaf_ids.push_back(leaf);
            }
        }

        // 2. Single batched AMX neural network forward pass
        int B = static_cast<int>(eval_slots.size());
        if (B > 0) {
            net_forward(*w, batch_X.data(), B, batch_logits.data(), batch_vals.data(), scratch);
            for (int b = 0; b < B; ++b) {
                int si = eval_slots[b];
                int32_t leaf = eval_leaf_ids[b];
                GameSlot& s = slots[si];
                const float* logits = batch_logits.data() + b * ACTION_DIM;
                float val = batch_vals[b];

                s.tree.expand(leaf, leaf_boards[si], logits);
                if (leaf == 0 && !s.root_expanded) {
                    s.root_expanded = true;
                    // KataGo playout-cap: apply Dirichlet exploration noise on full-search roots only
                    if (s.is_full_search) {
                        s.tree.add_dirichlet_noise(rng, dir_alpha, dir_eps);
                    }
                }
                s.tree.backup(paths[si], val);
                s.done_sims += 1;
            }
        }

        // 3. Advance any slot whose move search completed (or whose root was proven by MCTS-Solver)
        for (int i = 0; i < G; ++i) {
            GameSlot& s = slots[i];
            if (!s.active || !s.root_expanded) continue;
            if (s.done_sims < s.target_sims && s.tree.nodes[0].proven == 0) continue;

            // Record training sample (with KataGo root-Q blending on full searches)
            SampleRec rec;
            s.board.encode(rec.state);
            s.tree.get_policy(rec.policy);
            rec.pol_weight = (s.is_full_search || s.tree.nodes[0].proven == 1) ? 1.0f : 0.0f;
            rec.player = s.board.active_player();
            if (s.tree.nodes[0].proven != 0) {
                rec.has_root_q = 1;
                rec.root_q = static_cast<float>(s.tree.nodes[0].proven);
            } else if (s.is_full_search && s.tree.nodes[0].visits > 0) {
                rec.has_root_q = 1;
                rec.root_q = s.tree.nodes[0].value_sum / static_cast<float>(s.tree.nodes[0].visits);
            } else {
                rec.has_root_q = 0;
                rec.root_q = 0.0f;
            }
            rec.value = 0.0f;
            s.history.push_back(rec);

            float temp = (!s.is_random_open && s.ply < temp_plies) ? 1.0f : temp_late;
            uint8_t act = s.tree.sample_action(temp, rng);
            int res = s.board.step_action(act);
            s.ply += 1;

            if (res != -2) {
                // Game finished! Assign blended outcome + MCTS root-Q value targets
                if (res == 1) ++p1w;
                else if (res == 2) ++p2w;
                else ++drw;
                tsum += s.board.turns;

                for (auto& hrec : s.history) {
                    float z = (res == 0) ? draw_value : ((hrec.player == res) ? 1.0f : -1.0f);
                    hrec.value = hrec.has_root_q ? (0.70f * z + 0.30f * hrec.root_q) : z;
                    out_samples->push_back(hrec);
                }
                ++games_finished;
                start_new_game(s);
            } else {
                start_move_search(s);
            }
        }
    }

    *out_p1_wins = p1w;
    *out_p2_wins = p2w;
    *out_draws = drw;
    *out_total_turns = tsum;
}

} // namespace az

// -----------------------------------------------------------------------------
// C ABI Exports
// -----------------------------------------------------------------------------
extern "C" {

// Load network weights into global shared pointer.
// Flat contiguous float arrays in exact order:
// stem: stem_W(339*H), stem_b(H), stem_ln_w(H), stem_ln_b(H)
// for each block b in 0..num_blocks-1:
//   W1(H*H), b1(H), ln1_w(H), ln1_b(H), W2(H*H), b2(H), ln2_w(H), ln2_b(H)
// heads: pol_W(H*60), pol_b(60), val_W(H*1), val_b(1)
int az_load_weights(int hidden, int num_blocks, const float* flat_weights, int total_floats) {
    int expected = az::FEAT_DIM * hidden + 3 * hidden
                 + num_blocks * (2 * hidden * hidden + 6 * hidden)
                 + hidden * az::ACTION_DIM + az::ACTION_DIM
                 + hidden + 1;
    if (total_floats != expected) return 0;

    auto w = std::make_shared<az::NetWeights>();
    w->hidden = hidden;
    w->num_blocks = num_blocks;
    const float* p = flat_weights;
    auto take = [&](std::vector<float>& dst, int n) {
        dst.assign(p, p + n);
        p += n;
    };

    take(w->stem_W, az::FEAT_DIM * hidden);
    take(w->stem_b, hidden);
    take(w->stem_ln_w, hidden);
    take(w->stem_ln_b, hidden);

    w->blocks.resize(num_blocks);
    for (int bi = 0; bi < num_blocks; ++bi) {
        take(w->blocks[bi].W1, hidden * hidden);
        take(w->blocks[bi].b1, hidden);
        take(w->blocks[bi].ln1_w, hidden);
        take(w->blocks[bi].ln1_b, hidden);
        take(w->blocks[bi].W2, hidden * hidden);
        take(w->blocks[bi].b2, hidden);
        take(w->blocks[bi].ln2_w, hidden);
        take(w->blocks[bi].ln2_b, hidden);
    }

    take(w->pol_W, hidden * az::ACTION_DIM);
    take(w->pol_b, az::ACTION_DIM);
    take(w->val_W, hidden);
    take(w->val_b, 1);

    std::lock_guard<std::mutex> lk(az::g_weights_mutex);
    az::g_weights = w;
    return 1;
}

// Direct forward pass for parity testing
int az_eval_batch(const float* X, int B, float* out_logits, float* out_values) {
    auto w = az::get_weights();
    if (!w) return 0;
    az::NetScratch sc;
    az::net_forward(*w, X, B, out_logits, out_values, sc);
    return 1;
}

// Helper for exact Python parity testing of FastBoard step & encoding
int az_step_and_encode(
    uint8_t* cells25,
    int* starting_pid,
    int* first_move_exec,
    int* turns,
    int action,
    float* out_feat
) {
    az::FastBoard fb;
    std::memcpy(fb.cells, cells25, 25);
    fb.starting_pid = static_cast<uint8_t>(*starting_pid);
    fb.first_move_exec = static_cast<uint8_t>(*first_move_exec);
    fb.turns = static_cast<int16_t>(*turns);
    int res = -2;
    if (action >= 0) {
        res = fb.step_action(static_cast<uint8_t>(action));
    }
    std::memcpy(cells25, fb.cells, 25);
    *starting_pid = fb.starting_pid;
    *first_move_exec = fb.first_move_exec;
    *turns = fb.turns;
    if (out_feat) fb.encode(out_feat);
    return res;
}

// Single-move MCTS search using virtual-loss batching for AMX speed!
// Returns chosen action (0..59) or -1 if no legal moves.
int az_search_move(
    const uint8_t* cells25,
    int starting_pid,
    int first_move_exec,
    int turns,
    int num_sims,
    float c_puct,
    float temperature,
    int vl_batch,
    uint32_t seed,
    float* out_root_value,
    float* out_policy60
) {
    auto w = az::get_weights();
    if (!w) return -1;

    az::FastBoard fb;
    std::memcpy(fb.cells, cells25, 25);
    fb.starting_pid = static_cast<uint8_t>(starting_pid);
    fb.first_move_exec = static_cast<uint8_t>(first_move_exec);
    fb.turns = static_cast<int16_t>(turns);

    uint8_t legal[az::ACTION_DIM];
    if (fb.get_legal_actions(fb.active_player(), legal) == 0) {
        if (out_root_value) *out_root_value = 0.0f;
        if (out_policy60) std::memset(out_policy60, 0, sizeof(float) * az::ACTION_DIM);
        return -1;
    }

    az::MCTSTree tree;
    tree.reset(fb, num_sims * 40 + 64);
    az::NetScratch sc;

    // 1. Expand root
    float root_feat[az::FEAT_DIM];
    float root_logits[az::ACTION_DIM];
    float root_val = 0.0f;
    fb.encode(root_feat);
    az::net_forward(*w, root_feat, 1, root_logits, &root_val, sc);
    tree.expand(0, fb, root_logits);
    tree.nodes[0].visits = 1;
    tree.nodes[0].value_sum = root_val;

    // Fast check: if any child is an immediate winning move for active player, pick it right away!
    const uint8_t me = fb.active_player();
    const int fc = tree.nodes[0].first_child;
    const int nc = tree.nodes[0].num_children;
    for (int i = 0; i < nc; ++i) {
        const auto& ch = tree.nodes[fc + i];
        if (ch.terminal != -2) {
            int my_t = (ch.player == me) ? ch.terminal : -ch.terminal;
            if (my_t == 1) {
                if (out_root_value) *out_root_value = 1.0f;
                if (out_policy60) {
                    std::memset(out_policy60, 0, sizeof(float) * az::ACTION_DIM);
                    out_policy60[ch.action] = 1.0f;
                }
                return ch.action;
            }
        }
    }

    // 2. Virtual-loss batched MCTS simulations with fast NN transposition cache
    struct NNCacheEntry {
        uint64_t key = 0;
        float value = 0.0f;
        float logits[az::ACTION_DIM];
    };
    constexpr size_t CACHE_MASK = 4095; // 4096 entries
    std::vector<NNCacheEntry> nn_cache(CACHE_MASK + 1);

    const int BMAX = std::max(1, std::min(vl_batch, 32));
    std::vector<float> bX(BMAX * az::FEAT_DIM);
    std::vector<float> bL(BMAX * az::ACTION_DIM);
    std::vector<float> bV(BMAX);
    std::vector<std::vector<int32_t>> bPaths(BMAX);
    std::vector<az::FastBoard> bBoards(BMAX);
    std::vector<int32_t> bLeaves(BMAX);
    std::vector<uint64_t> bKeys(BMAX);

    int done = 1;
    while (done < num_sims && tree.nodes[0].proven == 0) {
        int want = std::min(BMAX, num_sims - done);
        int pending = 0;

        for (int k = 0; k < want; ++k) {
            if (tree.nodes[0].proven != 0) break;
            auto& path = bPaths[pending];
            auto& lb = bBoards[pending];
            int32_t leaf = tree.select_leaf(c_puct, 0.25f, path, lb);
            if (tree.nodes[leaf].terminal != -2 || tree.nodes[leaf].proven != 0) {
                float tv = (tree.nodes[leaf].proven != 0)
                         ? static_cast<float>(tree.nodes[leaf].proven)
                         : static_cast<float>(tree.nodes[leaf].terminal);
                tree.backup(path, tv);
                ++done;
            } else {
                uint64_t key = lb.hash_state();
                if (key == 0) key = 1;
                const auto& ce = nn_cache[key & CACHE_MASK];
                if (ce.key == key) {
                    tree.expand(leaf, lb, ce.logits);
                    tree.backup(path, ce.value);
                    ++done;
                } else {
                    // Apply virtual loss along path (penalize each child from its parent's perspective)
                    tree.nodes[path[0]].visits += 1;
                    for (size_t pi = 1; pi < path.size(); ++pi) {
                        int32_t pnid = path[pi - 1];
                        int32_t cnid = path[pi];
                        tree.nodes[cnid].visits += 1;
                        tree.nodes[cnid].value_sum += (tree.nodes[cnid].player == tree.nodes[pnid].player) ? -1.0f : 1.0f;
                    }
                    lb.encode(bX.data() + pending * az::FEAT_DIM);
                    bLeaves[pending] = leaf;
                    bKeys[pending] = key;
                    ++pending;
                }
            }
        }

        if (pending > 0) {
            az::net_forward(*w, bX.data(), pending, bL.data(), bV.data(), sc);
            for (int k = 0; k < pending; ++k) {
                const auto& path = bPaths[k];
                int32_t leaf = bLeaves[k];
                // Undo virtual loss
                tree.nodes[path[0]].visits -= 1;
                for (size_t pi = 1; pi < path.size(); ++pi) {
                    int32_t pnid = path[pi - 1];
                    int32_t cnid = path[pi];
                    tree.nodes[cnid].visits -= 1;
                    tree.nodes[cnid].value_sum -= (tree.nodes[cnid].player == tree.nodes[pnid].player) ? -1.0f : 1.0f;
                }
                const float* lg = bL.data() + k * az::ACTION_DIM;
                auto& ce = nn_cache[bKeys[k] & CACHE_MASK];
                ce.key = bKeys[k];
                ce.value = bV[k];
                std::memcpy(ce.logits, lg, sizeof(float) * az::ACTION_DIM);

                tree.expand(leaf, bBoards[k], lg);
                tree.backup(path, bV[k]);
                ++done;
            }
        }
    }

    if (out_root_value) {
        *out_root_value = tree.nodes[0].value_sum / static_cast<float>(std::max(1, tree.nodes[0].visits));
    }
    if (out_policy60) {
        tree.get_policy(out_policy60);
    }

    std::mt19937 rng(seed);
    return static_cast<int>(tree.sample_action(temperature, rng));
}

// Run multi-threaded pure AlphaZero self-play batch.
// Returns total number of training samples written (capped by max_samples).
int az_selfplay_batch(
    int num_games,
    int num_threads,
    int batch_games_per_thread,
    int sims_full,
    int sims_fast,
    float full_prob,
    float c_puct,
    float dir_alpha,
    float dir_eps,
    int temp_plies,
    float temp_late,
    float draw_value,
    uint32_t seed,
    int max_samples,
    float* out_states,      // [max_samples, 339]
    float* out_policies,    // [max_samples, 60]
    float* out_pol_weights, // [max_samples]
    float* out_values,      // [max_samples]
    int* out_stats4         // [p1_wins, p2_wins, draws, total_turns]
) {
    auto w = az::get_weights();
    if (!w || num_games <= 0) return 0;

    int nt = std::max(1, std::min(num_threads, num_games));
    std::vector<std::vector<az::SampleRec>> thread_samples(nt);
    std::vector<int> p1w(nt, 0), p2w(nt, 0), drw(nt, 0), tsum(nt, 0);
    std::vector<std::thread> threads;
    threads.reserve(nt);

    int base_g = num_games / nt;
    int rem_g = num_games % nt;

    for (int t = 0; t < nt; ++t) {
        int g = base_g + (t < rem_g ? 1 : 0);
        thread_samples[t].reserve(static_cast<size_t>(g) * 16);
        threads.emplace_back(
            az::selfplay_worker_fn,
            w.get(), g, batch_games_per_thread,
            sims_full, sims_fast, full_prob,
            c_puct, dir_alpha, dir_eps,
            temp_plies, temp_late, draw_value,
            seed + static_cast<uint32_t>(t * 1000003u + 17u),
            &thread_samples[t], &p1w[t], &p2w[t], &drw[t], &tsum[t]
        );
    }
    for (auto& th : threads) th.join();

    int total_p1 = 0, total_p2 = 0, total_d = 0, total_t = 0;
    int written = 0;
    for (int t = 0; t < nt; ++t) {
        total_p1 += p1w[t];
        total_p2 += p2w[t];
        total_d += drw[t];
        total_t += tsum[t];
        for (const auto& s : thread_samples[t]) {
            if (written >= max_samples) break;
            std::memcpy(out_states + static_cast<size_t>(written) * az::FEAT_DIM, s.state, sizeof(float) * az::FEAT_DIM);
            std::memcpy(out_policies + static_cast<size_t>(written) * az::ACTION_DIM, s.policy, sizeof(float) * az::ACTION_DIM);
            out_pol_weights[written] = s.pol_weight;
            out_values[written] = s.value;
            ++written;
        }
    }

    if (out_stats4) {
        out_stats4[0] = total_p1;
        out_stats4[1] = total_p2;
        out_stats4[2] = total_d;
        out_stats4[3] = total_t;
    }
    return written;
}

} // extern "C"
