#pragma once

namespace fmt {
	template <typename... Args>
	using format_string = const char*;

	struct format_parse_context {
		constexpr const char* begin() const { return ""; }
		constexpr const char* end() const { return ""; }
	};

	template <typename Out, typename... Args>
	Out format_to(Out out, const char*, Args&&...) {
		return out;
	}

	template <typename T, typename Char = char, typename Enable = void>
	struct formatter {
		constexpr const char* parse(const format_parse_context& ctx) { return ctx.begin(); }
		template <typename FormatContext>
		auto format(const T&, FormatContext& ctx) const -> decltype(ctx.out()) {
			return ctx.out();
		}
	};
}
