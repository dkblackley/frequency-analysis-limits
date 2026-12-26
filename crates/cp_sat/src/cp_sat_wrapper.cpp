#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include <ortools/sat/cp_model.h>
#include <ortools/sat/cp_model_checker.h>
#include <ortools/sat/cp_model_solver.h>
#include <ortools/sat/model.h>
#include <ortools/util/time_limit.h>
#include <google/protobuf/io/coded_stream.h>

namespace sat = operations_research::sat;

extern "C" unsigned char*
cp_sat_wrapper_solve(
    unsigned char* model_buf,
    size_t model_size,
    size_t* out_size)
{
    sat::CpModelProto model;
    bool res = model.ParseFromArray(model_buf, model_size);
    assert(res);

    sat::CpSolverResponse response = sat::Solve(model);

    *out_size = response.ByteSizeLong();
    unsigned char* out_buf = (unsigned char*) malloc(*out_size);
    res = response.SerializeToArray(out_buf, *out_size);
    assert(res);

    return out_buf;
}

 extern "C" unsigned char*
 cp_sat_wrapper_solve_with_parameters(
     unsigned char* model_buf,
     size_t model_size,
     unsigned char* params_buf,
     size_t params_size,
     size_t* out_size)
 {
    sat::CpModelProto model;
    bool res = model.ParseFromArray(model_buf, model_size);
    assert(res);

    sat::SatParameters params;
    res = params.ParseFromArray(params_buf, params_size);
    assert(res);

    sat::CpSolverResponse response = sat::SolveWithParameters(model, params);

    *out_size = response.ByteSizeLong();
    unsigned char* out_buf = (unsigned char*) malloc(*out_size);
    res = response.SerializeToArray(out_buf, *out_size);
    assert(res);

    return out_buf;
}

extern "C" char*
cp_sat_wrapper_cp_model_stats(unsigned char* model_buf, size_t model_size) {
    sat::CpModelProto model;
    const bool res = model.ParseFromArray(model_buf, model_size);
    assert(res);

    const std::string stats = sat::CpModelStats(model);
    return strdup(stats.c_str());
}

extern "C" char*
cp_sat_wrapper_cp_solver_response_stats(
    unsigned char* response_buf,
    size_t response_size,
    bool has_objective)
{
    sat::CpSolverResponse response;
    const bool res = response.ParseFromArray(response_buf, response_size);
    assert(res);

    const std::string stats = sat::CpSolverResponseStats(response, has_objective);
    return strdup(stats.c_str());
}

extern "C" char*
cp_sat_wrapper_validate_cp_model(unsigned char* model_buf, size_t model_size) {
    sat::CpModelProto model;
    const bool res = model.ParseFromArray(model_buf, model_size);
    assert(res);

    const std::string stats = sat::ValidateCpModel(model);
    return strdup(stats.c_str());
}

extern "C" bool
cp_sat_wrapper_solution_is_feasible(
    unsigned char* model_buf,
    size_t model_size,
    const int64_t* solution_buf,
    size_t solution_size)
{
    sat::CpModelProto model;
    const bool res = model.ParseFromArray(model_buf, model_size);
    assert(res);

    std::vector<int64_t> variable_values;
    variable_values.reserve(solution_size);
    for (size_t i = 0; i < solution_size; ++i) {
        variable_values.push_back(solution_buf[i]);
    }

    return sat::SolutionIsFeasible(model, variable_values);
}

// Return true to stop the search.
typedef bool (*cp_sat_solution_callback)(void* user, const unsigned char* response_buf, size_t response_size);
typedef bool (*cp_sat_bound_callback)(void* user, double bound);

// A model received in several serialized pieces, which protobuf merges: each piece must be below
// protobuf's 2 GiB limit, but not the whole model.
extern "C" void* cp_sat_wrapper_model_new() { return new sat::CpModelProto(); }

extern "C" void cp_sat_wrapper_model_delete(void* model) {
    delete static_cast<sat::CpModelProto*>(model);
}

extern "C" bool cp_sat_wrapper_model_merge(void* model, const unsigned char* buf, size_t size) {
    google::protobuf::io::CodedInputStream input(buf, (int) size);
    return static_cast<sat::CpModelProto*>(model)->MergeFromCodedStream(&input);
}

// Either callback can be null. They can be called from any solver thread.
// `stop` can be null: setting it (from any thread) stops the search, and OR-Tools sets it when it stops.
static_assert(sizeof(std::atomic<bool>) == 1, "Rust's AtomicBool is one byte");

extern "C" unsigned char*
cp_sat_wrapper_solve_with_callbacks(
    const void* model_proto,
    const unsigned char* params_buf,
    size_t params_size,
    cp_sat_solution_callback on_solution,
    void* solution_user,
    cp_sat_bound_callback on_bound,
    void* bound_user,
    std::atomic<bool>* stop,
    size_t* out_size)
{
    const sat::CpModelProto& proto = *static_cast<const sat::CpModelProto*>(model_proto);

    sat::SatParameters params;
    bool res = params.ParseFromArray(params_buf, params_size);
    assert(res);

    sat::Model model;
    model.Add(sat::NewSatParameters(params));
    if (stop != nullptr) {
        model.GetOrCreate<operations_research::TimeLimit>()->RegisterExternalBooleanAsLimit(stop);
    }
    if (on_solution != nullptr) {
        model.Add(sat::NewFeasibleSolutionObserver(
            [&model, on_solution, solution_user](const sat::CpSolverResponse& r) {
                const std::string buf = r.SerializeAsString();
                if (on_solution(solution_user, (const unsigned char*) buf.data(), buf.size())) {
                    sat::StopSearch(&model);
                }
            }));
    }
    if (on_bound != nullptr) {
        model.Add(sat::NewBestBoundCallback([&model, on_bound, bound_user](double bound) {
            if (on_bound(bound_user, bound)) sat::StopSearch(&model);
        }));
    }

    const sat::CpSolverResponse response = sat::SolveCpModel(proto, &model);

    *out_size = response.ByteSizeLong();
    unsigned char* out_buf = (unsigned char*) malloc(*out_size);
    res = response.SerializeToArray(out_buf, *out_size);
    assert(res);

    return out_buf;
}
