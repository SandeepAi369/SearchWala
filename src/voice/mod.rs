//! Voice typing. `backend` is the contract shared by the Browser, Local and
//! Cloud backends; the other modules are the Local one, a pure Rust streaming
//! speech engine that keeps audio on this machine.

pub mod backend;
mod decoder;
mod encoder;
pub mod engine;
mod gguf;
mod kernels;
pub mod local;
mod mel;
mod pool;

pub use kernels::SIMD;
