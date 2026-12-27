#include <game/Game.hpp>
#include <game/Piece.hpp>
#include <game/PlacementMove.hpp>
#include <minmax/MinMaxStrategy.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

using namespace Alphalcazar::Game;
using namespace Alphalcazar::Strategy::MinMax;

namespace {
	struct CachedMove {
		int x;
		int y;
		int pieceType;
		int score;
	};

	constexpr std::size_t c_MaxCacheEntries = 65536;

	inline std::uint64_t HashState(
		int depth,
		int playerId,
		int startingPlayerId,
		int firstMoveExecuted,
		int numPieces,
		const int* px,
		const int* py,
		const int* ptype,
		const int* powner,
		const int* pdir
	) {
		// Order-independent piece accumulation + state mix (FNV-1a 64-bit)
		std::uint64_t h = 14695981039346656037ULL;
		auto mix = [&h](std::uint64_t v) {
			h ^= v;
			h *= 1099511628211ULL;
		};
		mix(static_cast<std::uint64_t>(depth));
		mix(static_cast<std::uint64_t>(playerId));
		mix(static_cast<std::uint64_t>(startingPlayerId));
		mix(static_cast<std::uint64_t>(firstMoveExecuted));

		// Board has at most 25 coordinates; pack into fixed-order slots for exact canonical hash
		std::uint32_t slots[25] = {};
		for (int i = 0; i < numPieces; ++i) {
			int idx = px[i] * 5 + py[i];
			if (idx >= 0 && idx < 25) {
				slots[idx] = static_cast<std::uint32_t>((powner[i] << 8) | (ptype[i] << 4) | pdir[i]);
			}
		}
		for (int i = 0; i < 25; ++i) {
			if (slots[i] != 0) {
				mix((static_cast<std::uint64_t>(i) << 16) | slots[i]);
			}
		}
		return h;
	}

	// Lock-free per-thread cache & strategy for single-threaded worker calls (Apple Silicon multiprocessing)
	thread_local std::unordered_map<std::uint64_t, CachedMove> tl_MoveCache;
	thread_local std::unordered_map<int, std::unique_ptr<MinMaxStrategy>> tl_SingleStrategies;

	// Shared mutex-protected strategies for multithreaded UI calls
	std::mutex g_MultiMutex;
	std::unordered_map<int, std::unique_ptr<MinMaxStrategy>> g_MultiStrategies;

	MinMaxStrategy& GetSingleStrategy(Depth depth) {
		auto it = tl_SingleStrategies.find(depth);
		if (it == tl_SingleStrategies.end()) {
			auto [ins, _] = tl_SingleStrategies.emplace(depth, std::make_unique<MinMaxStrategy>(depth, false));
			return *ins->second;
		}
		return *it->second;
	}

	MinMaxStrategy& GetMultiStrategy(Depth depth) {
		auto it = g_MultiStrategies.find(depth);
		if (it == g_MultiStrategies.end()) {
			auto [ins, _] = g_MultiStrategies.emplace(depth, std::make_unique<MinMaxStrategy>(depth, true));
			return *ins->second;
		}
		return *it->second;
	}
}

extern "C" int compute_minmax_move(
	int depth,
	int multithreaded,
	int player_id,
	int starting_player_id,
	int first_move_executed,
	int turn,
	int num_pieces,
	const int* px,
	const int* py,
	const int* ptype,
	const int* powner,
	const int* pdir,
	int* out_x,
	int* out_y,
	int* out_piece_type,
	int* out_score
) {
	if (depth < 1) depth = 1;
	if (depth > 8) depth = 8;

	const bool useMulti = (multithreaded != 0);
	const std::uint64_t stateHash = HashState(
		depth, player_id, starting_player_id, first_move_executed,
		num_pieces, px, py, ptype, powner, pdir
	);

	if (!useMulti) {
		auto it = tl_MoveCache.find(stateHash);
		if (it != tl_MoveCache.end()) {
			*out_x = it->second.x;
			*out_y = it->second.y;
			*out_piece_type = it->second.pieceType;
			*out_score = it->second.score;
			return 1;
		}
	}

	Game game;
	GameState& st = game.GetState();
	st.PlayerWithInitiative = static_cast<PlayerId>(starting_player_id);
	st.FirstMoveExecuted = (first_move_executed != 0);
	st.Turn = static_cast<std::uint16_t>(turn);

	Board& board = game.GetBoard();
	for (int i = 0; i < num_pieces; ++i) {
		Coordinates coord{ static_cast<Coordinate>(px[i]), static_cast<Coordinate>(py[i]) };
		Piece piece{ static_cast<PlayerId>(powner[i]), static_cast<PieceType>(ptype[i]) };
		Direction dir = static_cast<Direction>(pdir[i]);
		board.PlacePiece(coord, piece, dir);
	}

	const PlayerId pid = static_cast<PlayerId>(player_id);
	const auto legalMoves = game.GetLegalMoves(pid);
	if (legalMoves.empty()) {
		return 0;
	}

	PlacementMove bestMove;
	int score = 0;
	if (useMulti) {
		std::lock_guard<std::mutex> lock(g_MultiMutex);
		MinMaxStrategy& strategy = GetMultiStrategy(static_cast<Depth>(depth));
		bestMove = strategy.Execute(pid, legalMoves, game);
		score = static_cast<int>(strategy.GetLastExecutedMoveScore());
	} else {
		MinMaxStrategy& strategy = GetSingleStrategy(static_cast<Depth>(depth));
		bestMove = strategy.Execute(pid, legalMoves, game);
		score = static_cast<int>(strategy.GetLastExecutedMoveScore());
		if (tl_MoveCache.size() >= c_MaxCacheEntries) {
			tl_MoveCache.clear();
		}
		tl_MoveCache.emplace(
			stateHash,
			CachedMove{
				static_cast<int>(bestMove.Coordinates.x),
				static_cast<int>(bestMove.Coordinates.y),
				static_cast<int>(bestMove.PieceType),
				score
			}
		);
	}

	*out_x = static_cast<int>(bestMove.Coordinates.x);
	*out_y = static_cast<int>(bestMove.Coordinates.y);
	*out_piece_type = static_cast<int>(bestMove.PieceType);
	*out_score = score;
	return 1;
}
