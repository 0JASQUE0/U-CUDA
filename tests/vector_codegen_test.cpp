// Standalone CPU checks for the same scheme descriptions sent to the precision worker.
#include "../libs/analysis/src/vector_codegen.h"
#include "support/builtin_cases.h"
#include "ucuda/analysis/analysis_session.h"
#include "ucuda/platform/platform_paths.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

std::string exe_dir() { return platform::executable_dir(); }

namespace {
using ucuda::full_precision::VectorFields;
using ucuda::full_precision::add_vector_scheme;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Fn>
void rejects(Fn fn, const std::string& label) {
    try { fn(); }
    catch (const std::exception& e) {
        check(*e.what() != '\0', "Empty error on " + label);
        return;
    }
    throw std::runtime_error("Accepted " + label);
}

System ode() {
    System s;
    s.vars = {"x", "y", "z", "w"};
    s.params = {"rate"};
    s.rhs = {"-rate*x", "x-y", "y-z", "z-w"};
    return s;
}

VectorFields make(const System& sys, const std::string& scheme, const AdaptiveSettings& ad = {},
                  const std::vector<CustomScheme>& custom = {}) {
    VectorFields fields{{"p0", "1.0000000000000000000000000000000000000001"}};
    try {
        add_vector_scheme(fields, sys, custom, scheme, ad);
    } catch (const std::exception& e) {
        throw std::runtime_error(scheme + ": " + e.what());
    }
    check(fields.at("scheme") == (sys.is_map ? "map" : scheme) && fields.at("p0").size() == 42,
          "Wrong scheme or changed parameter");
    if (!sys.is_map && (ad.enabled || scheme_is_multistep(scheme))) {
        const auto& src = fields.at("adaptive_source");
        check(fields.at("adaptive") == "1" && src.find("configure_adaptive(") != std::string::npos &&
              src.find("ucuda_adaptive.cuh") != std::string::npos, "Missing adaptive driver for " + scheme);
    } else {
        check(fields.at("adaptive") == "0" && !fields.at("body").empty(), "Missing fixed step for " + scheme);
    }
    return fields;
}

void builtins() {
    AdaptiveSettings ad;
    ad.enabled = true;
    for (const auto& entry : regression::builtin_cases()) {
        auto s = ode();
        s.is_map = entry.scheme == Scheme::Map;
        const auto name = regression::builtin_display_name(entry.scheme);
        const auto f = make(s, name);
        {
            ExactCodegenLiterals exact;
            check(f.at("body") == codegen_scheme(s, entry.scheme), "Changed fixed step for " + name);
        }
        check(std::stoi(f.at("order")) > 0, "Missing order for " + name);
        if (!s.is_map && adaptive_scheme_name_supported(name)) make(s, name, ad);
    }
    auto s = ode();
    for (int i = 4; i < 40; ++i) {
        s.vars.push_back("v" + std::to_string(i));
        s.rhs.push_back("-" + s.vars.back());
    }
    const auto rk4 = make(s, "RK4").at("body");
    check(rk4.find("X1[39]") != std::string::npos && rk4.find("k[39][j]") != std::string::npos,
          "40th RK4 stage variable lost");
    check(make(s, "RK45", ad).at("adaptive_source").find("P.atol[39]") != std::string::npos,
          "40th tolerance lost");
    check(make(ode(), kBdfSchemeOde).at("bdf_fixed") == "1", "Missing fixed BDF mode");
    check(make(ode(), kBdfSchemeOde, ad).at("bdf_fixed") == "0", "Adaptive BDF became fixed");
    auto map = ode();
    map.is_map = true;
    check(make(map, kBdfSchemeOde, ad).at("body") == codegen_scheme(map, Scheme::Map),
          "Map used a stale ODE method");
    rejects([] { make(ode(), "RK99"); }, "unknown scheme");
    rejects([] { make(ode(), "Extr(missing|1,2)"); }, "unknown base");
    rejects([] { make(ode(), kBdfSchemeDae); }, "DAE BDF on ODE");
    rejects([&] { make(ode(), "Euler", ad); }, "builtin without an embedded pair");
}

void dae() {
    AdaptiveSettings ad;
    ad.enabled = true;
    System base = ode();
    base.dae_nx = 3;
    base.rhs = {"y", "z", "w", "w-x"};
    for (const auto& name : dae_scheme_names()) {
        auto sys = base;
        if (name.find("GGL") != std::string::npos) sys.rhs.back() = "y";
        if (name == "DAE CD (index 2)") sys.rhs.back() = "z";
        make(sys, name);
        make(sys, name, ad);
    }
    check(make(base, kBdfSchemeDae, ad).at("extra_x") == "0", "Index one DAE unexpectedly extended");
    base.rhs.back() = "y";
    const auto bdf = make(base, kBdfSchemeDae, ad);
    check(bdf.at("extra_x") == "1" && bdf.at("adaptive_source").find("UCUDA_BDF_NX 3") != std::string::npos,
          "Missing index-three BDF extension");
    rejects([&] { make(base, "Euler"); }, "ODE scheme on DAE");
}

void custom_and_wrappers() {
    CustomScheme step;
    step.name = "UserEuler";
    step.order = 1;
    step.body = "for (int i = 0; i < AMOUNTOFX; ++i) X[i] -= h * a[1] * X[i];";
    const auto sys = ode();
    const auto fixed = make(sys, step.name, {}, {step});
    check(fixed.at("body") == step.body, "Changed custom step");
    AdaptiveSettings ad;
    ad.enabled = true;
    const auto doubled = make(sys, step.name, ad, {step});
    const auto& source = doubled.at("adaptive_source");
    check(source.find(step.body) != std::string::npos && source.find("ucuda_t + half") != std::string::npos &&
          source.find("P.q = 1;") != std::string::npos, "Missing custom half steps");
    make(sys, "Comp(UserEuler|0.5,0.5)", {}, {step});
    make(sys, "Comp(CD|0.5,0.5)");
    for (const auto& name : {"Extr(UserEuler|1,2,3)", "ExtrZ(Complex CD|1,2)", "Extr(RK4|1,2)"}) {
        make(sys, name, {}, {step});
        make(sys, name, ad, {step});
    }
    step.order = 0;
    rejects([&] { make(sys, step.name, ad, {step}); }, "custom step without order");
    step.body = "X[4] = X[0];";
    rejects([&] { make(sys, step.name, {}, {step}); }, "custom state index beyond the system");
    step.body = "X[0] += a[6];";
    rejects([&] { make(sys, step.name, {}, {step}); }, "custom parameter index beyond the KRS tail");
    step.body.clear();
    rejects([&] { make(sys, step.name, {}, {step}); }, "empty custom step");
}

void exact_inputs() {
    auto s = ode();
    const std::string literal = "1.0000000000000000000000000000000000000001";
    s.rhs[3] = "-" + literal + "*w+t";
    const auto legacy = compute_krs_for_scheme({}, s, "Euler");
    check(!legacy.empty() && legacy.find(literal) == std::string::npos, "Unexpected legacy decimal formatting");
    auto fields = make(s, "Euler");
    check(fields.at("body").find(literal) != std::string::npos, "Lost RHS literal");
    check(make(s, "Implicit Euler").at("body").find(literal) != std::string::npos, "Lost Jacobian literal");
    auto logs = s;
    logs.rhs[3] = "log2(w) + log10(w)";
    check(make(logs, "Implicit Euler").at("body").find("log((numb)2.0)") != std::string::npos,
          "Jacobian used binary64 ln(2)");
    AdaptiveSettings ad;
    ad.enabled = ad.raw_nodes = true;
    const auto rk = make(s, "RK45", ad);
    check(rk.at("body").find("0x1.999999999999a") != std::string::npos &&
          rk.at("adaptive_source").find("0x1.999999999999a") != std::string::npos &&
          rk.at("body").find("(numb)0 + M[1][0]") != std::string::npos, "Rounded RK45 coefficients");
    check(make(s, "DOP853", ad).at("adaptive_source").find("(numb)0 + AE[0][0]") != std::string::npos,
          "Rounded DOP853 auxiliary time nodes");
    ad.rtol = "1e-40";
    ad.atol = "1e-60,1e-63,1e-65,1e-70";
    ad.max_rej = "0";
    ad.ctrl = "Hairer numb";
    ad.ctrl_params = {"0.899999999999999999999", "0.2", "10", "0.04", "0.75"};
    add_vector_scheme(fields, s, {}, "RK45", ad, true);
    const auto& source = fields.at("ref_adaptive_source");
    check(fields.at("scheme") == "Euler" && fields.at("ref_scheme") == "RK45" &&
          fields.at("ref_raw_nodes") == "1" && fields.at("raw_nodes") == "0", "Reference changed primary settings");
    for (const auto& token : {literal, ad.rtol, std::string("1e-70"), ad.ctrl_params[0]})
        check(source.find(token) != std::string::npos, "Lost adaptive input " + token);
    check(source.find("P.maxrej = -1;") != std::string::npos &&
          source.find("ucuda_ctrl_custom_prep") != std::string::npos, "Missing controller configuration");
    ad.atol = "2n*PI/3";
    check(make(s, "RK45", ad).at("adaptive_source").find("1e9") != std::string::npos,
          "Lost SI suffix or named constant");
    ad.atol = "1,2";
    rejects([&] { make(s, "RK45", ad); }, "wrong atol width");
    ad.atol = ad.rtol = "0";
    rejects([&] { make(s, "RK45", ad); }, "all zero tolerances");
    ad.rtol = "1e-5000";
    check(make(s, "RK45", ad).at("adaptive_source").find("1e-5000") != std::string::npos,
          "Tolerance below binary64 range lost");
    ad.hmin = "0.001";
    ad.hmax = "0.0001";
    rejects([&] { make(s, "RK45", ad); }, "inverted step bounds");
    ad.hmin.clear();
    ad.hmax.clear();
    auto fixed = ad;
    fixed.enabled = false;
    check(make(s, kBdfSchemeOde, fixed).at("adaptive_source").find("1e-5000") != std::string::npos,
          "Fixed BDF lost its startup tolerance");
    ad.atol = "1e-12";
    for (const char* invalid : {"1e-8\"); bad(); //", "PI();", "p", "#define X 0", "sin(pi)", "1.2.3",
                                "5e-", "1/*ok*/", "0x1.2p1", "-0.01", "1e-8\n1"}) {
        ad.rtol = invalid;
        rejects([&] { make(s, "RK45", ad); }, "malformed or negative tolerance");
    }
    ad.atol = "0";
    ad.h0 = ad.rtol = "(" + literal + " - 1)";
    auto exact = make(s, "RK45", ad);
    check(exact.at("adaptive_source").find("P.h0 = ((numb)" + literal + " - (numb)1.0);") != std::string::npos,
          "Premature evaluation of h0 or tolerance");
    ad.h0.clear();
    ad.atol = "1e-12";
    ad.rtol = "1e-10";
    ad.ctrl_params[0] = "1\n#error";
    rejects([&] { make(s, "RK45", ad); }, "malformed controller parameter");
    ad.ctrl_params[0] = "0.9";
    ad.hmin = "-1e-10";
    rejects([&] { make(s, "RK45", ad); }, "negative minimum step");
    ad.hmin.clear();
    ad.ctrl = "Missing controller";
    rejects([&] { make(s, "RK45", ad); }, "unknown controller");
    check(compute_krs_for_scheme({}, s, "Euler") == legacy, "Precision scope affected subsequent legacy codegen");
}
namespace fs = std::filesystem;

// Analytic y(t)=exp(-t), evaluated independently with Decimal at 80 significant digits.
// DAE constraints and their first derivatives stay at zero. Maps use y(n)=2^-n.
void emit(const fs::path& root) {
    static const char* const decay[] = {
        "1",
        "0.99004983374916805357390597718003655777207908125383746688387874529314772716874530",
        "0.98019867330675530222081410422530886629971240046914407772520393105806684155402202",
        "0.97044553354850817693252835195919433348673681552894362053211350044158042970360192",
        "0.96078943915232320943921069132324588602797209371791657162343963381104215442081972",
        "0.95122942450071400909142531977965216065708744934037313453024956606670315516848694",
        "0.94176453358424870953715278327114970609468866254183922137404723542032121596266899",
        "0.93239381990594822885797263248496785436006837774845739760549345889487342922795881",
        "0.92311634638663578291075984957238881004358306314608649938789299606240909382361940",
        "0.91393118527122818674735354649952061021058519482680977666358826542290840855016393",
        "0.90483741803595957316424905944643662119470536098040095205625731705577996534424836",
    };
    fs::create_directories(root);
    int serial = 0;
    const auto write = [](const fs::path& path, const std::string& data) {
        std::ofstream out(path, std::ios::binary);
        out << data;
        out.close();
        check(out.good(), "Cannot write " + path.u8string());
    };
    auto sample = [&](const System& sys, const std::string& scheme, bool use_adaptive,
                      const std::vector<CustomScheme>& custom = {}) {
        AdaptiveSettings ad;
        ad.enabled = use_adaptive;
        ad.rtol = "1e-6";
        ad.atol = "1e-8";
        const bool map = sys.is_map, dae = sys.dae_nx >= 0;
        VectorFields fields{{"native","1"}, {"vector","1"}, {"mode","quad_full"}, {"method","trajectory"},
            {"model","custom"}, {"dims","4"}, {"nparams","1"}, {"dae_nx",std::to_string(sys.dae_nx)},
            {"duration",map ? "10" : "0.1"}, {"h",map ? "1" : "0.01"}, {"discard","0"}, {"stride","1"},
            {"maximum","0"}, {"symmetry","0.5"}, {"cd_fp_iters","4"}, {"newton_tol","1e-10"},
            {"newton_max_iters","8"}, {"newton_full","0"}, {"p0","1"}, {"x0","1"}};
        fields["x1"] = fields["x2"] = fields["x3"] = dae ? "0" : "1";
        add_vector_scheme(fields, sys, custom, scheme, ad);
        const auto dir = root / ("case-" + std::to_string(++serial));
        check(fs::create_directory(dir), "Existing fixture directory " + dir.u8string());
        write(dir / "info.txt", scheme + (use_adaptive ? " (adaptive)\n" : " (fixed)\n"));
        std::ostringstream job, reference;
        for (const auto& entry : fields) {
            if (entry.first == "body" || entry.first == "adaptive_source")
                write(dir / (entry.first + ".cpp"), entry.second);
            else job << entry.first << '=' << entry.second << '\n';
        }
        write(dir / "job.txt", job.str());
        reference << "t,x,y,z,w\n" << std::setprecision(17);
        for (int i = 0; i <= 10; ++i) {
            if (map) {
                reference << i;
                for (int k = 0; k < 4; ++k) reference << ',' << 1.0 / (1 << i);
            } else {
                reference << (i < 10 ? "0.0" : "0.") << i << ',' << decay[i];
                for (int k = 1; k < 4; ++k) reference << ',' << (dae ? "0" : decay[i]);
            }
            reference << '\n';
        }
        write(dir / "reference.txt", reference.str());
    };
    auto sys = ode();
    sys.rhs = {"-rate*x", "-rate*y", "-rate*z", "-rate*w"};
    for (const auto& entry : regression::builtin_cases()) {
        auto model = sys;
        model.is_map = entry.scheme == Scheme::Map;
        if (model.is_map) model.rhs = {"x/2", "y/2", "z/2", "w/2"};
        const auto name = regression::builtin_display_name(entry.scheme);
        sample(model, name, false);
        if (!model.is_map && adaptive_scheme_name_supported(name)) sample(model, name, true);
    }
    CustomScheme user;
    user.name = "UserEuler";
    user.body = "for (int i = 0; i < AMOUNTOFX; ++i) X[i] -= h * a[1] * X[i];";
    for (bool adaptive : {false, true}) {
        for (const char* name : {"UserEuler", "Extr(UserEuler|1,2,3)", "ExtrZ(Complex CD|1,2)",
                                 "Extr(RK4|1,2)", "BDF 1-5"})
            sample(sys, name, adaptive, {user});
        if (!adaptive) {
            sample(sys, "Comp(UserEuler|0.5,0.5)", false, {user});
            sample(sys, "Comp(CD|0.5,0.5)", false);
        }
        auto dae = sys;
        dae.dae_nx = 3;
        dae.rhs = {"-rate*x", "z", "w", "w+y"};
        for (const auto& name : dae_scheme_names()) {
            auto model = dae;
            if (name.find("GGL") != std::string::npos) model.rhs.back() = "y";
            if (name == "DAE CD (index 2)") model.rhs.back() = "z";
            sample(model, name, adaptive);
        }
        sample(dae, kBdfSchemeDae, adaptive);
    }
    std::cout << "Wrote " << serial << " vector fixtures to " << root.u8string() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--emit") {
            emit(fs::u8path(argv[2]));
            return 0;
        }
        check(argc == 1, "Use --emit <directory> to generate worker fixtures");
        builtins();
        dae();
        custom_and_wrappers();
        exact_inputs();
        std::cout << "Vector scheme generation passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
