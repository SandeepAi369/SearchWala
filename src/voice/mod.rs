//! Voice typing. `backend` is the contract shared by the Browser, Local and
//! Custom backends; the other modules are the Local one, a pure Rust streaming
//! speech engine that keeps audio on this machine.

pub mod backend;
pub mod custom;
mod decoder;
mod encoder;
pub mod engine;
mod gain;
mod gguf;
pub mod http;
mod kernels;
mod listener;
pub mod local;
mod mel;
pub mod model;
mod pool;

pub use kernels::SIMD;
