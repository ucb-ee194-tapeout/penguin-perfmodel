// atlas-dasm: Atlas instructions as assembly text, one line in and one line out
//
// Each input line is `<pc> <word>` in hex, with or without 0x. Each output line is the word's
// assembly text, or empty when the word is not an Atlas instruction. The output is flushed after
// every line, so another program can hold it open and ask about one instruction at a time. The PC
// is accepted for that protocol's sake: Atlas text prints branch offsets, not targets

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use atlas_isa::Instruction;

const USAGE: &str = "usage: atlas-dasm < lines\n\n\
Reads lines of `<pc> <word>` in hex on stdin and prints each word as Atlas assembly, or an empty\n\
line when it does not decode. Flushes after every line.";

// parses a hex number, with or without a 0x prefix
fn hex(text: &str) -> Option<u64> {
    let digits = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
    u64::from_str_radix(digits, 16).ok()
}

// the word of one `<pc> <word>` line, or None when the line is not two hex numbers with a 32-bit word
fn word(line: &str) -> Option<u32> {
    let mut fields = line.split_whitespace();
    let (_pc, word, rest) = (hex(fields.next()?)?, hex(fields.next()?)?, fields.next());
    if rest.is_some() {
        return None;
    }
    u32::try_from(word).ok()
}

fn main() -> ExitCode {
    if std::env::args().len() > 1 {
        eprintln!("{USAGE}");
        let help = std::env::args().nth(1).is_some_and(|a| a == "-h" || a == "--help");
        return if help { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let mut out = io::stdout().lock();
    for (n, line) in io::stdin().lock().lines().enumerate() {
        let line = match line {
            Ok(line) => line,
            Err(err) => {
                eprintln!("atlas-dasm: reading stdin: {err}");
                return ExitCode::FAILURE;
            }
        };
        let Some(word) = word(&line) else {
            eprintln!("atlas-dasm: line {}: expected `<pc> <word>` in hex, got {line:?}", n + 1);
            return ExitCode::FAILURE;
        };
        let text = Instruction::decode(word).map(|insn| insn.to_string()).unwrap_or_default();
        if writeln!(out, "{text}").and_then(|()| out.flush()).is_err() {
            // the reader closed the pipe: nothing left to answer
            return ExitCode::SUCCESS;
        }
    }
    ExitCode::SUCCESS
}
