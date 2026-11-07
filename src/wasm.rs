//! Browser exports over a plain C ABI, no wasm-bindgen. JS protocol:
//! `p = buffer(n)`, write `n` input bytes at `p`, `len = render(input, output)`,
//! then read `|len|` UTF-8 bytes at `buffer_ptr()`: the diagram, or the error if `len < 0`.

use std::cell::RefCell;

use crate::{Input, Output};

thread_local! {
    static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Resize the shared buffer to `len` bytes and return its address.
#[unsafe(no_mangle)]
pub extern "C" fn buffer(len: usize) -> *mut u8 {
    BUF.with_borrow_mut(|b| {
        b.resize(len, 0);
        b.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn buffer_ptr() -> *const u8 {
    BUF.with_borrow(Vec::as_ptr)
}

/// `input`: 0 TOML, 1 HF config.json, 2 ONNX. `output`: 0 SVG, 1 TikZ, 2 TikZ snippet.
#[unsafe(no_mangle)]
pub extern "C" fn render(input: u32, output: u32) -> i32 {
    let input = match input {
        1 => Input::HfJson,
        2 => Input::Onnx,
        _ => Input::Toml,
    };
    let output = match output {
        1 => Output::Tikz,
        2 => Output::TikzSnippet,
        _ => Output::Svg,
    };
    BUF.with_borrow_mut(|b| {
        let (text, ok) = match crate::render(b, input, output) {
            Ok(s) => (s, true),
            Err(e) => (format!("{e:#}"), false),
        };
        *b = text.into_bytes();
        let len = i32::try_from(b.len()).unwrap_or(i32::MAX);
        if ok { len } else { -len }
    })
}
