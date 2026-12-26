use crate::proto;
use libc::{c_char, c_void};
use prost::Message;
use std::any::Any;
use std::ffi::CStr;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

type SolutionTrampoline = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> bool;
type BoundTrampoline = unsafe extern "C" fn(*mut c_void, f64) -> bool;

extern "C" {
    fn cp_sat_wrapper_solve(
        model_buf: *const u8,
        model_size: usize,
        out_size: &mut usize,
    ) -> *mut u8;
    fn cp_sat_wrapper_solve_with_parameters(
        model_buf: *const u8,
        model_size: usize,
        params_buf: *const u8,
        params_size: usize,
        out_size: &mut usize,
    ) -> *mut u8;
    fn cp_sat_wrapper_model_new() -> *mut c_void;
    fn cp_sat_wrapper_model_delete(model: *mut c_void);
    fn cp_sat_wrapper_model_merge(model: *mut c_void, buf: *const u8, size: usize) -> bool;
    fn cp_sat_wrapper_solve_with_callbacks(
        model: *const c_void,
        params_buf: *const u8,
        params_size: usize,
        on_solution: Option<SolutionTrampoline>,
        solution_user: *mut c_void,
        on_bound: Option<BoundTrampoline>,
        bound_user: *mut c_void,
        stop: *const AtomicBool,
        out_size: &mut usize,
    ) -> *mut u8;
    fn cp_sat_wrapper_cp_model_stats(model_buf: *const u8, model_size: usize) -> *mut c_char;
    fn cp_sat_wrapper_cp_solver_response_stats(
        response_buf: *const u8,
        response_size: usize,
        has_objective: bool,
    ) -> *mut c_char;
    fn cp_sat_wrapper_validate_cp_model(model_buf: *const u8, model_size: usize) -> *mut c_char;
    fn cp_sat_wrapper_solution_is_feasible(
        model_buf: *const u8,
        model_size: usize,
        solution_buf: *const i64,
        solution_size: usize,
    ) -> bool;
}

/// protobuf refuses messages over 2 GiB: fail with a clear message instead of a C++ assertion.
fn encode_model(model: &proto::CpModelProto) -> Vec<u8> {
    let len = model.encoded_len();
    assert!(
        len <= i32::MAX as usize,
        "the CP-SAT model is {} bytes once serialized, over protobuf's 2 GiB limit",
        len
    );
    let mut buf = Vec::with_capacity(len);
    model.encode(&mut buf).unwrap();
    buf
}

/// Solves the given [CpModelProto][crate::proto::CpModelProto] and
/// returns an instance of
/// [CpSolverResponse][crate::proto::CpSolverResponse].
pub fn solve(model: &proto::CpModelProto) -> proto::CpSolverResponse {
    let buf = encode_model(model);
    let mut out_size = 0;
    let res = unsafe { cp_sat_wrapper_solve(buf.as_ptr(), buf.len(), &mut out_size) };
    let out_slice = unsafe { std::slice::from_raw_parts(res, out_size) };
    let response = proto::CpSolverResponse::decode(out_slice).unwrap();
    unsafe { libc::free(res as _) };
    response
}

/// Solves the given [CpModelProto][crate::proto::CpModelProto] with
/// the given parameters.
pub fn solve_with_parameters(
    model: &proto::CpModelProto,
    params: &proto::SatParameters,
) -> proto::CpSolverResponse {
    let model_buf = encode_model(model);
    let mut params_buf = Vec::default();
    params.encode(&mut params_buf).unwrap();

    let mut out_size = 0;
    let res = unsafe {
        cp_sat_wrapper_solve_with_parameters(
            model_buf.as_ptr(),
            model_buf.len(),
            params_buf.as_ptr(),
            params_buf.len(),
            &mut out_size,
        )
    };
    let out_slice = unsafe { std::slice::from_raw_parts(res, out_size) };
    let response = proto::CpSolverResponse::decode(out_slice).unwrap();
    unsafe { libc::free(res as _) };
    response
}

/// Returns a string with some statistics on the given
/// [CpModelProto][crate::proto::CpModelProto].
pub fn cp_model_stats(model: &proto::CpModelProto) -> String {
    let model_buf = encode_model(model);
    let char_ptr = unsafe { cp_sat_wrapper_cp_model_stats(model_buf.as_ptr(), model_buf.len()) };
    let res = unsafe { CStr::from_ptr(char_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { libc::free(char_ptr as _) };
    res
}

/// Returns a string with some statistics on the solver response.
///
/// If the second argument is false, we will just display NA for the
/// objective value instead of zero. It is not really needed but it
/// makes things a bit clearer to see that there is no objective.
pub fn cp_solver_response_stats(response: &proto::CpSolverResponse, has_objective: bool) -> String {
    let mut response_buf = Vec::default();
    response.encode(&mut response_buf).unwrap();
    let char_ptr = unsafe {
        cp_sat_wrapper_cp_solver_response_stats(
            response_buf.as_ptr(),
            response_buf.len(),
            has_objective,
        )
    };
    let res = unsafe { CStr::from_ptr(char_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { libc::free(char_ptr as _) };
    res
}

/// Verifies that the given model satisfies all the properties
/// described in the proto comments. Returns an empty string if it is
/// the case, otherwise fails at the first error and returns a
/// human-readable description of the issue.
pub fn validate_cp_model(model: &proto::CpModelProto) -> String {
    let model_buf = encode_model(model);
    let char_ptr = unsafe { cp_sat_wrapper_validate_cp_model(model_buf.as_ptr(), model_buf.len()) };
    let res = unsafe { CStr::from_ptr(char_ptr) }
        .to_str()
        .unwrap()
        .to_owned();
    unsafe { libc::free(char_ptr as _) };
    res
}

/// Verifies that the given variable assignment is a feasible solution
/// of the given model. The values vector should be in one to one
/// correspondence with the model.variables() list of variables.
///
/// # Example
///
/// ```
/// # use cp_sat::builder::CpModelBuilder;
/// # use cp_sat::proto::CpSolverStatus;
/// # use cp_sat::ffi::solution_is_feasible;
/// let mut model = CpModelBuilder::default();
/// let x = model.new_bool_var();
/// let y = model.new_bool_var();
/// model.add_and([x, y]);
/// assert!(solution_is_feasible(model.proto(), &[1, 1]));
/// assert!(!solution_is_feasible(model.proto(), &[1, 0]));
/// assert!(!solution_is_feasible(model.proto(), &[0, 1]));
/// assert!(!solution_is_feasible(model.proto(), &[0, 0]));
/// ```
pub fn solution_is_feasible(model: &proto::CpModelProto, solution: &[i64]) -> bool {
    let model_buf = encode_model(model);
    unsafe {
        cp_sat_wrapper_solution_is_feasible(
            model_buf.as_ptr(),
            model_buf.len(),
            solution.as_ptr(),
            solution.len(),
        )
    }
}

type SolutionFn<'a> = Box<dyn FnMut(&proto::CpSolverResponse) -> ControlFlow<()> + Send + 'a>;
type BoundFn<'a> = Box<dyn FnMut(f64) -> ControlFlow<()> + Send + 'a>;

/// Callbacks for [solve_with_callbacks]. Return `ControlFlow::Break(())` from any of them to stop the
/// search: the solve then returns the best solution so far.
///
/// They can run on any solver thread (hence `Send`) and the search waits for them, so keep them short.
#[derive(Default)]
pub struct Callbacks<'a> {
    on_solution: Option<SolutionFn<'a>>,
    on_best_bound: Option<BoundFn<'a>>,
    stop_when: Option<&'a AtomicBool>,
}

impl<'a> Callbacks<'a> {
    /// Called on each improving solution when there is an objective, and on every solution when
    /// `enumerate_all_solutions` is set. `IntVar::solution_value` works on the response it gets.
    pub fn on_solution(
        mut self,
        f: impl FnMut(&proto::CpSolverResponse) -> ControlFlow<()> + Send + 'a,
    ) -> Self {
        self.on_solution = Some(Box::new(f));
        self
    }

    /// Called on each strictly better bound on the objective (optimization problems only).
    pub fn on_best_bound(mut self, f: impl FnMut(f64) -> ControlFlow<()> + Send + 'a) -> Self {
        self.on_best_bound = Some(Box::new(f));
        self
    }

    /// Stops the search once `flag` is true: set it from another thread (memory limit, user abort...).
    /// The solve then returns the best solution so far, if any. OR-Tools may also set the flag itself
    /// when it stops, so use a new one for each solve.
    pub fn stop_when(mut self, flag: &'a AtomicBool) -> Self {
        self.stop_when = Some(flag);
        self
    }
}

struct CallbackState<F> {
    f: F,
    stopped: bool,
    panic: Option<Box<dyn Any + Send>>,
}

impl<F> CallbackState<F> {
    fn new(f: F) -> Mutex<Self> {
        Mutex::new(CallbackState { f, stopped: false, panic: None })
    }

    /// Returns true if the search must stop. A panic must not unwind through C++: it is kept, and
    /// resumed once the solver has returned.
    fn call(state: &Mutex<Self>, run: impl FnOnce(&mut F) -> ControlFlow<()>) -> bool {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.stopped {
            match catch_unwind(AssertUnwindSafe(|| run(&mut state.f))) {
                Ok(flow) => state.stopped = flow.is_break(),
                Err(panic) => {
                    state.stopped = true;
                    state.panic = Some(panic);
                }
            }
        }
        state.stopped
    }
}

unsafe extern "C" fn solution_trampoline(user: *mut c_void, buf: *const u8, size: usize) -> bool {
    let state = &*(user as *const Mutex<CallbackState<SolutionFn<'_>>>);
    CallbackState::call(state, |f| {
        let bytes = if size == 0 { &[][..] } else { std::slice::from_raw_parts(buf, size) };
        f(&proto::CpSolverResponse::decode(bytes).unwrap())
    })
}

unsafe extern "C" fn bound_trampoline(user: *mut c_void, bound: f64) -> bool {
    let state = &*(user as *const Mutex<CallbackState<BoundFn<'_>>>);
    CallbackState::call(state, |f| f(bound))
}

/// A CpModelProto on the C++ side.
struct CppModel(*mut c_void);

impl CppModel {
    /// Sends the model in pieces of about `piece` bytes, so that the whole model can be over
    /// protobuf's 2 GiB limit, and is never entirely in memory in serialized form.
    fn new(model: &proto::CpModelProto, piece: usize) -> Self {
        let cpp = CppModel(unsafe { cp_sat_wrapper_model_new() });
        let mut buf = Vec::new();
        for constraint in &model.constraints {
            prost::encoding::message::encode(CONSTRAINTS_TAG, constraint, &mut buf);
            if buf.len() >= piece {
                cpp.merge(&buf);
                buf.clear();
            }
        }
        cpp.merge(&buf);
        // everything but the constraints
        let rest = proto::CpModelProto {
            name: model.name.clone(),
            variables: model.variables.clone(),
            constraints: vec![],
            objective: model.objective.clone(),
            floating_point_objective: model.floating_point_objective.clone(),
            search_strategy: model.search_strategy.clone(),
            solution_hint: model.solution_hint.clone(),
            assumptions: model.assumptions.clone(),
            symmetry: model.symmetry.clone(),
        };
        cpp.merge(&encode_model(&rest));
        cpp
    }

    fn merge(&self, buf: &[u8]) {
        assert!(buf.len() <= i32::MAX as usize, "a single constraint is over protobuf's 2 GiB limit");
        let ok = unsafe { cp_sat_wrapper_model_merge(self.0, buf.as_ptr(), buf.len()) };
        assert!(ok, "OR-Tools could not parse the model");
    }
}

impl Drop for CppModel {
    fn drop(&mut self) {
        unsafe { cp_sat_wrapper_model_delete(self.0) }
    }
}

/// Field number of `CpModelProto.constraints`
const CONSTRAINTS_TAG: u32 = 3;

/// Solves the given model, calling `callbacks` during the search. The model can be over protobuf's
/// 2 GiB limit (each constraint can't). A panic in a callback stops the
/// search and is propagated to the caller.
pub fn solve_with_callbacks(
    model: &proto::CpModelProto,
    params: &proto::SatParameters,
    callbacks: Callbacks<'_>,
) -> proto::CpSolverResponse {
    let cpp_model = CppModel::new(model, 256 << 20);
    let mut params_buf = Vec::default();
    params.encode(&mut params_buf).unwrap();

    let on_solution = callbacks.on_solution.map(CallbackState::new);
    let on_bound = callbacks.on_best_bound.map(CallbackState::new);
    fn user<T>(state: &Option<T>) -> *mut c_void {
        state.as_ref().map_or(std::ptr::null_mut(), |s| s as *const T as *mut c_void)
    }

    let mut out_size = 0;
    let res = unsafe {
        cp_sat_wrapper_solve_with_callbacks(
            cpp_model.0,
            params_buf.as_ptr(),
            params_buf.len(),
            on_solution.as_ref().map(|_| solution_trampoline as SolutionTrampoline),
            user(&on_solution),
            on_bound.as_ref().map(|_| bound_trampoline as BoundTrampoline),
            user(&on_bound),
            callbacks.stop_when.map_or(std::ptr::null(), |f| f as *const AtomicBool),
            &mut out_size,
        )
    };
    let out_slice = unsafe { std::slice::from_raw_parts(res, out_size) };
    let response = proto::CpSolverResponse::decode(out_slice).unwrap();
    unsafe { libc::free(res as _) };

    let panics = vec![
        on_solution.and_then(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).panic),
        on_bound.and_then(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).panic),
    ];
    if let Some(panic) = panics.into_iter().flatten().next() {
        resume_unwind(panic);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::CpModelBuilder;

    #[test]
    fn pieces_give_the_same_model() {
        let mut model = CpModelBuilder::default();
        let vars: Vec<_> = (0..5).map(|_| model.new_int_var([(0, 9)])).collect();
        model.add_all_different(vars.iter().copied());
        for w in vars.windows(2) {
            model.add_allowed_assignments([w[0], w[1]], [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 1]]);
        }
        model.maximize(vars[0]);
        let expected = model.solve();
        assert_eq!(expected.objective_value, 6.);
        for piece in [1, 40, 1 << 20] {
            let cpp = CppModel::new(model.proto(), piece);
            let mut size = 0;
            let mut params = vec![];
            proto::SatParameters::default().encode(&mut params).unwrap();
            let r = unsafe {
                let p = cp_sat_wrapper_solve_with_callbacks(
                    cpp.0, params.as_ptr(), params.len(), None, std::ptr::null_mut(), None, std::ptr::null_mut(), std::ptr::null(), &mut size,
                );
                let r = proto::CpSolverResponse::decode(std::slice::from_raw_parts(p, size)).unwrap();
                libc::free(p as _);
                r
            };
            assert_eq!(r.solution, expected.solution);
        }
    }
}
