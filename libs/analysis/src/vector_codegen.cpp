#include "vector_codegen.h"
#include "ucuda/analysis/analysis_session.h"
#include "ucuda/numerics/krs_cpu.h"
#include "ucuda/numerics/multistep_bdf.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace ucuda::full_precision {
namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

const CustomScheme* find_custom(const std::vector<CustomScheme>& custom, const std::string& name) {
    for (const auto& cs : custom) if (cs.name == name) return &cs;
    return nullptr;
}

int method_order(const System& sys, const std::vector<CustomScheme>& custom, const std::string& scheme) {
    // The legacy name-to-enum helper returns Euler for unknown strings. Validate
    // names first, including the bases of wrappers loaded from saved sessions.
    if (sys.is_map) return 1; // Maps always use their own iteration, even with a stale scheme field.
    if (scheme_is_multistep(scheme)) {
        require((sys.dae_nx >= 0) == (scheme == kBdfSchemeDae),
                "Select the BDF 1-5 method matching the system type.");
        return 5;
    }
    if (sys.dae_nx >= 0) {
        DaeScheme ds;
        require(dae_scheme_from_name(scheme, &ds), "Unknown DAE scheme: " + scheme);
        return dae_scheme_order(ds);
    }
    if (auto cs = find_custom(custom, scheme)) return cs->order;
    int order = 0;
    bool symmetric = false;
    if (builtin_scheme_traits(scheme, &order, &symmetric)) return order;
    ExtrapolationSpec ex;
    if (parse_extrapolation_name(scheme, &ex)) {
        if (auto base = find_custom(custom, ex.base)) {
            order = base->order;
            symmetric = base->symmetric;
        } else {
            require(builtin_scheme_traits(ex.base, &order, &symmetric), "Unknown base: " + ex.base);
        }
        require(order > 0, "Extrapolation needs a positive base order");
        return extrapolation_order((int)ex.n.size(), order, extrapolation_symmetric(ex.re_at_output, symmetric));
    }
    CompositionSpec comp;
    if (parse_composition_name(scheme, &comp)) return 0; // symbolic coefficients need a measured order
    throw std::invalid_argument("Unknown numerical scheme: " + scheme);
}

std::string join(const std::vector<std::string>& values) {
    std::string text;
    for (const auto& item : values) {
        if (!text.empty()) text += ',';
        text += item;
    }
    return text;
}

struct Controller {
    int id = UCUDA_CTRL_HAIRER;
    bool hairer = false;
    std::vector<std::string> values;
    std::string body;
};

Controller controller(const AdaptiveSettings& st, int q) {
    Controller c;
    int count = 0;
    const auto* list = adaptive_builtin_ctrls(&count, true);
    const auto* builtin = std::find_if(list, list + count, [&](const auto& x) { return x.name == st.ctrl; });
    if (builtin != list + count) {
        c.id = builtin->id;
        c.hairer = c.id == UCUDA_CTRL_HAIRER || c.id == UCUDA_CTRL_CUSTOM;
        if (builtin->body) c.body = adaptive_ctrl_pack(builtin->prep ? builtin->prep : "", builtin->body);
        for (double d : adaptive_ctrl_defaults(c.hairer ? UCUDA_CTRL_HAIRER : c.id, q))
            c.values.push_back(fmt_num_shortest(d));
    } else {
        AdaptiveUserCtrl user;
        require(adaptive_find_user_ctrl(st.ctrl, &user), "Unknown step controller: " + st.ctrl);
        if (user.kind == kUserCtrlFilter) {
            c.id = UCUDA_CTRL_FILTER;
            for (double d : adaptive_ctrl_defaults(c.id, q)) c.values.push_back(fmt_num_shortest(d));
        } else {
            require(user.body.find_first_not_of(" \t\r\n") != std::string::npos, "Empty controller body");
            require(user.par_names.size() <= UCUDA_CTL_NPAR, "Too many controller parameters");
            c.id = UCUDA_CTRL_CUSTOM;
            c.hairer = user.hairer_rules != 0;
            c.body = adaptive_ctrl_pack(user.prep, user.body);
            c.values.resize(user.par_names.size(), "0");
        }
        // Preserve the library's original parameter text, including sub-double increments.
        require(user.par_values.size() <= c.values.size(), "Too many controller defaults");
        std::copy(user.par_values.begin(), user.par_values.end(), c.values.begin());
    }
    if (!st.ctrl_params.empty()) {
        require(st.ctrl_params.size() == c.values.size(), "Wrong number of controller parameters");
        c.values = st.ctrl_params;
    }
    return c;
}

const std::regex decimal(R"([+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?)");

std::string number(const std::string& text, const char* field, int sign = -1, bool* any_nonzero = nullptr) {
    // Only a decimal token is eligible for quoting. Everything else goes
    // through the equations parser, which emits arithmetic without free names.
    const auto first = text.find_first_not_of(" \t");
    const auto error = std::string("Invalid ") + field;
    require(first != std::string::npos && text.size() <= 1024 && text.find('\0') == std::string::npos, error);
    const auto value = text.substr(first, text.find_last_not_of(" \t") - first + 1);
    if (std::regex_match(value, decimal)) {
        const auto mantissa = value.substr(0, value.find_first_of("eE"));
        const bool nonzero = mantissa.find_first_of("123456789") != std::string::npos;
        require(sign < 0 || ((!nonzero || value[0] != '-') && (!sign || nonzero)), error);
        if (any_nonzero && nonzero) *any_nonzero = true;
        return "from_text(\"" + value + "\")";
    }
    // Whitelist arithmetic tokens before parsing the expression. Check its
    // sign and range in the worker, where e.g. (1+1e-40)-1 can be nonzero.
    std::string arithmetic;
    const char* last = value.c_str() + value.size();
    for (const char* p = value.c_str(); *p; ) {
        if (std::isdigit((unsigned char)*p) || *p == '.') {
            std::cmatch token;
            require(std::regex_search(p, last, token, decimal, std::regex_constants::match_continuous), error);
            const auto digits = token.str();
            p += token.length();
            int scale = num_parse_detail::si_prefix(p);
            arithmetic += "(" + digits;
            if (scale) arithmetic += (scale < 0 ? "/1e" : "*1e") + std::to_string(std::abs(scale));
            arithmetic += ")";
        } else if (*p == 'p' || *p == 'P') {
            require(p[1] == 'i' || p[1] == 'I', error);
            arithmetic += "pi";
            p += 2;
        } else {
            require(std::strchr(" \t()+-*/^", *p) != nullptr, error);
            arithmetic += *p++;
        }
    }
    if (any_nonzero) *any_nonzero = true;
    return "(" + normalize_value(arithmetic) + ")";
}

void configure(std::ostringstream& out, const AdaptiveSettings& st, const AdaptiveCode& code,
               const Controller& ctrl, int n) {
    std::string tol = st.atol;
    std::replace(tol.begin(), tol.end(), ';', ',');
    auto atol = adaptive_split_list(tol);
    require(atol.size() == 1 || (int)atol.size() == n, "Give one atol or one per variable");
    const auto present = [](const std::string& s) { return s.find_first_not_of(" \t") != std::string::npos; };
    int maxrej = 0;
    if (present(st.max_rej)) {
        double value;
        require(parse_num_checked(st.max_rej, value) && value >= 0 && value <= 1e9 && value == std::floor(value),
                "Maximum rejections must be a nonnegative integer");
        maxrej = value == 0 ? UCUDA_AD_NO_RETRY : (int)value;
    }
    bool any_tol = false;
    out << "static void configure_adaptive(UcudaAdaptParams& P) {\n"
        << "    P.rtol = " << number(st.rtol, "rtol", 0, &any_tol) << ";\n";
    for (int i = 0; i < n; ++i)
        out << "    P.atol[" << i << "] = " << number(atol.size() == 1 ? atol[0] : atol[i], "atol", 0, &any_tol) << ";\n";
    require(any_tol, "rtol and atol cannot both be zero");
    double lo, hi;
    if (std::regex_match(st.hmin, decimal) && std::regex_match(st.hmax, decimal) &&
        parse_num_checked(st.hmin, lo) && parse_num_checked(st.hmax, hi))
        require(lo <= hi, "Minimum step exceeds maximum step");
    out << "    P.h0 = " << (present(st.h0) ? number(st.h0, "h0", 1) : "0") << ";\n"
        << "    P.hmin = " << (present(st.hmin) ? number(st.hmin, "hmin", 1) : "0") << ";\n"
        << "    P.hmax = " << (present(st.hmax) ? number(st.hmax, "hmax", 1) : "UCUDA_AD_BIG") << ";\n"
        << "    P.q = " << code.q << "; P.nlo = " << code.nlo << "; P.maxrej = " << maxrej << ";\n"
        << "    P.ctrl = " << ctrl.id << "; P.clip = P.h0mode = " << ctrl.hairer << ";\n"
        << "    P.emb_rhs = " << code.emb_rhs << "; P.dprep_rhs = " << code.dprep_rhs << ";\n";
    for (size_t i = 0; i < ctrl.values.size(); ++i)
        out << "    P.c[" << i << "] = " << number(ctrl.values[i], "controller parameter") << ";\n";
    out << "}\n";
}

AdaptiveCode bdf_code(const System& system, bool fixed, int& n, std::ostringstream& out) {
    System prepared;
    std::string why;
    if (!bdf_prepare_system(system, prepared, &why)) throw std::invalid_argument(why);
    n = (int)prepared.vars.size();
    AdaptiveCode code;
    codegen_bdf_bodies(prepared, code.rhs, code.dprep, "D");
    code.p = 5; code.q = 4; code.nlo = 1; code.emb_rhs = 1;
    out << "#define UCUDA_BDF_DRIVER 1\n"
        << "#define UCUDA_BDF_NX " << (prepared.dae_nx < 0 ? n : prepared.dae_nx) << "\n"
        << "#define UCUDA_BDF_NSLOT " << newton_slot(prepared) << "\n"
        << "#define UCUDA_BDF_KIDX {";
    for (int i = 0; i < n; ++i)
        out << (i ? "," : "") << (i < (int)prepared.dae_index.size() ? std::max(1, prepared.dae_index[i]) : 1);
    out << "}\n";
    if (fixed) out << "#define UCUDA_BDF_FIXED 1\n";
    return code;
}

void emit_driver(std::ostringstream& out, const AdaptiveCode& code, const Controller& ctrl, int n) {
    // Match the native adaptive_part.cu interfaces. A uniform time argument also
    // supports custom steps using ucuda_t with an autonomous right hand side.
    out << "#define UCUDA_AD_KRS_FUNCS 1\n"
           "#define UCUDA_AD_ALL_CTRL 1\n"
           "#ifndef UCUDA_AD_EXACT_CTL\n#define UCUDA_AD_EXACT_CTL 1\n#endif\n"
           "#ifndef UCUDA_NONAUTONOMOUS\n#define UCUDA_NONAUTONOMOUS 1\n#endif\n"
           "#ifndef __device__\n#define __device__\n#endif\n"
           "#ifndef __host__\n#define __host__\n#endif\n"
           "#ifndef __forceinline__\n#define __forceinline__ inline\n#endif\n"
           "static void ucuda_krs_rhs(const numb* X, const numb ucuda_t, const numb* a, numb* F) {\n"
        << code.rhs << "\n}\n"
           "static void ucuda_krs_emb(const numb* X, const numb* F0, const numb ucuda_t, const numb* a,\n"
           "    const numb h, numb* Y, numb* E, numb* F1, numb* W) {\n"
        << code.emb << "\n}\n"
           "static void ucuda_krs_dprep(const numb* X, const numb* Y, const numb* F0, const numb* F1,\n"
           "    const numb ucuda_t, const numb* a, const numb h, numb* W, numb* D) {\n"
        << code.dprep << "\n}\n"
           "static void ucuda_krs_deval(const numb* D, const numb th, numb* Yo) {\n"
        << code.deval << "\n}\n"
           "#define UCUDA_ADAPT_LAYOUT_ONLY\n#include \"ucuda_adaptive.cuh\"\n#undef UCUDA_ADAPT_LAYOUT_ONLY\n"
        << adaptive_ctrl_source(ctrl.body)
        << "\n#include \"ucuda_adaptive.cuh\"\n"
           "static_assert(UCUDA_AD_MAXN >= " << n << ", \"Adaptive header cannot hold the state\");\n";
}

} // namespace

void add_vector_scheme(VectorFields& fields, const System& sys, const std::vector<CustomScheme>& custom,
                       const std::string& scheme, const AdaptiveSettings& adaptive, bool reference) {
    require(!sys.vars.empty(), "Set at least one state variable");
    require(sys.is_map || (!scheme.empty() && scheme.find_first_of("\r\n\0", 0, 3) == std::string::npos),
            "Invalid numerical scheme");
    ExactCodegenLiterals exact;
    int order = method_order(sys, custom, scheme);
    const bool bdf = !sys.is_map && scheme_is_multistep(scheme);
    const bool fixed_bdf = bdf && !adaptive.enabled;
    const bool driver = bdf || (adaptive.enabled && !sys.is_map);
    std::string body;
    if (!bdf) {
        std::string why;
        body = compute_krs_for_scheme(custom, sys, scheme, &why);
        require(body.find_first_not_of(" \t\r\n") != std::string::npos, why.empty() ? "Empty KRS body" : why);
        if (!custom.empty()) {
            std::vector<KrsCpuDiag> diags;
            if (!krs_cpu_check_indices(body, (int)sys.vars.size(), (int)sys.params.size()+1+kSchemeTailSlots, diags))
                throw std::invalid_argument(diags.front().message);
        }
    }
    int n = (int)sys.vars.size();
    std::ostringstream out;
    Controller ctrl;
    if (driver) {
        AdaptiveCode code;
        if (bdf) {
            code = bdf_code(sys, fixed_bdf, n, out);
        } else if (sys.dae_nx < 0 && find_custom(custom, scheme)) {
            code = codegen_adaptive_custom(sys, body, order);
        } else {
            code = adaptive_code_for_scheme(custom, sys, scheme);
        }
        if (sys.dae_nx >= 0 && sys.dae_nx < n)
            out << "#define UCUDA_AD_DAE_NX " << sys.dae_nx << "\n";
        // BDF has its own DASSL controller. Its request still needs tolerances.
        ctrl = controller(bdf ? AdaptiveSettings{} : adaptive, code.q);
        emit_driver(out, code, ctrl, n);
        if (fixed_bdf) {
            // The BDF startup still uses the selected error tolerances before switching to fixed h.
            auto start = adaptive;
            start.h0.clear(); start.hmin.clear(); start.hmax.clear();
            configure(out, start, code, ctrl, n);
        } else configure(out, adaptive, code, ctrl, n);
        order = code.p;
    }
    const std::string pre = reference ? "ref_" : "";
    fields[pre + "scheme"] = sys.is_map ? "map" : scheme;
    fields[pre + "order"] = std::to_string(order);
    fields[pre + "body"] = std::move(body);
    fields[pre + "adaptive"] = driver ? "1" : "0";
    fields[pre + "adaptive_source"] = out.str();
    fields[pre + "bdf_fixed"] = fixed_bdf ? "1" : "0";
    fields[pre + "extra_x"] = std::to_string(n - (int)sys.vars.size());
    fields[pre + "raw_nodes"] = driver && !fixed_bdf && adaptive.raw_nodes ? "1" : "0";
    fields[pre + "rtol"] = adaptive.rtol;
    fields[pre + "atol"] = adaptive.atol;
    fields[pre + "h0"] = adaptive.h0;
    fields[pre + "hmin"] = adaptive.hmin;
    fields[pre + "hmax"] = adaptive.hmax;
    fields[pre + "max_rej"] = adaptive.max_rej;
    fields[pre + "ctrl"] = bdf ? "DASSL" : adaptive.ctrl;
    fields[pre + "ctrl_params"] = join(ctrl.values);
    fields[pre + "ad_peak_interp"] = std::to_string(adaptive.peak_interp);
    fields[pre + "lyap_renorm"] = std::to_string(adaptive.lyap_renorm);
    fields[pre + "max_points"] = adaptive.max_points;
}

} // namespace ucuda::full_precision
