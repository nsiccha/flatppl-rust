//! Tokenizer for canonical FlatPPL surface syntax (spec §05).
//!
//! Produces a flat [`Token`] stream. A few spec rules are handled here rather
//! than in the parser:
//!
//! - **Newlines as separators only at depth 0.** Inside an unclosed `(`/`[`,
//!   a newline is whitespace (implicit line continuation, §05); at bracket
//!   depth 0 it becomes a [`TokenKind::Newline`] statement separator, unless the
//!   line ends on a `ContinuationOp` (see [`is_continuation_op`]).
//! - **Maximal munch** for dotted operators (`.+`, `.==`, …) vs the field/axis
//!   dot, and for the trailing-dot real literal (`1.` is `1.0`).
//! - **Comments** (`#`, `###`) are discarded; **doc-comments** (`%`, `%%%`)
//!   become [`TokenKind::Doc`] tokens the parser attaches to bindings. A `#` or
//!   `%` line runs to the end of its line: a `;` inside it is comment text, not a
//!   statement separator.

use crate::error::{Error, Result};
use flatppl_core::Scalar;

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    /// Byte offsets into the source `[start, end)`, for spans/diagnostics.
    pub start: u32,
    pub end: u32,
    pub line: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    // Literals and identifiers.
    Number(Scalar),
    Str(String),
    Name(String),

    // Grouping and separators.
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Newline,

    // Binding / structural punctuation.
    Assign,    // =
    Tilde,     // ~
    Walrus,    // :=
    Colon,     // :
    Arrow,     // ->
    Dot,       // .   (field access or axis prefix — parser decides by context)
    DotLParen, // .(  (dot-call broadcast)

    // Plain operators.
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Lt,
    Gt,
    EqEq,
    BangEq,
    Le,
    Ge,
    AmpAmp,
    PipePipe,
    Bang,

    // Dotted (broadcast) operators — the same set, dot-prefixed.
    DotPlus,
    DotMinus,
    DotStar,
    DotSlash,
    DotCaret,
    DotLt,
    DotGt,
    DotEqEq,
    DotBangEq,
    DotLe,
    DotGe,
    DotAmpAmp,
    DotPipePipe,
    DotBang,

    /// A doc-comment (`%`/`%%%`), with an optional markup tag and content lines.
    Doc(Doc),

    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Doc {
    pub tag: Option<String>,
    pub lines: Vec<String>,
    /// `true` for a trailing single-line `% …` (after a binding's RHS); leading
    /// otherwise. Block `%%%` forms are always leading.
    pub trailing: bool,
}

/// Tokenize `input` into a [`Token`] stream terminated by [`TokenKind::Eof`].
pub fn tokenize(input: &str) -> Result<Vec<Token>> {
    Lexer::new(input).run()
}

struct Lexer {
    chars: Vec<char>,
    /// Byte offset of `chars[i]`, for span reporting (`offsets[i]`).
    offsets: Vec<u32>,
    pos: usize,
    line: u32,
    bracket_depth: i32,
    /// Whether the last significant token could end an expression (so a `%` on
    /// the same line is a *trailing* doc-comment, and a newline is a separator).
    after_value: bool,
    tokens: Vec<Token>,
}

impl Lexer {
    fn new(input: &str) -> Self {
        let chars: Vec<char> = input.chars().collect();
        let mut offsets = Vec::with_capacity(chars.len() + 1);
        let mut byte = 0u32;
        for c in &chars {
            offsets.push(byte);
            byte += c.len_utf8() as u32;
        }
        offsets.push(byte);
        Lexer {
            chars,
            offsets,
            pos: 0,
            line: 1,
            bracket_depth: 0,
            after_value: false,
            tokens: Vec::new(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek2(&self) -> Option<char> {
        self.chars.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied();
        if let Some(ch) = c {
            // §05 `Newline ::= LF | CR | CRLF`, so a lone CR opens a line too.
            // The LF of a CRLF pair must not count a second one.
            let crlf_tail = ch == '\n' && self.pos > 0 && self.chars[self.pos - 1] == '\r';
            self.pos += 1;
            if (ch == '\n' || ch == '\r') && !crlf_tail {
                self.line += 1;
            }
        }
        c
    }

    /// An error spanning byte offset `start` to the current position
    /// (widened to at least the character under the cursor, so an
    /// unconsumed offending character is still covered).
    fn err_span(&self, start: u32, line: u32, message: impl Into<String>) -> Error {
        let here = self.offsets[self.pos.min(self.chars.len())];
        let next = self.offsets[(self.pos + 1).min(self.chars.len())];
        let end = if here > start {
            here
        } else {
            next.max(start + 1)
        };
        Error::at_span(line, (start, end), message)
    }

    fn run(mut self) -> Result<Vec<Token>> {
        loop {
            self.skip_inline_ws_and_comments()?;
            let Some(c) = self.peek() else { break };

            if c == '\n' || c == '\r' {
                self.lex_newline();
                continue;
            }
            if c == '%' {
                self.lex_doc()?;
                continue;
            }
            self.lex_token(c)?;
        }
        let end = self.byte_pos();
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            start: end,
            end,
            line: self.line,
        });
        Ok(self.tokens)
    }

    fn byte_pos(&self) -> u32 {
        self.offsets[self.pos.min(self.offsets.len() - 1)]
    }

    /// Skip spaces/tabs, `#` line comments, and `###` block comments. Does NOT
    /// consume newlines (those are separators, handled separately).
    fn skip_inline_ws_and_comments(&mut self) -> Result<()> {
        loop {
            match self.peek() {
                Some(' ' | '\t') => {
                    self.bump();
                }
                Some('#') => {
                    // `###` alone on a line opens a block comment; otherwise a
                    // line comment to the end of the line (spec §05). A `;` inside
                    // it is comment text.
                    if self.is_block_fence('#') {
                        self.skip_block_comment()?;
                    } else {
                        while let Some(c) = self.peek() {
                            if c == '\n' || c == '\r' {
                                break;
                            }
                            self.bump();
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    /// Is the upcoming run exactly a `fence`×3 alone on its line (only
    /// horizontal whitespace before the newline)? Used for `###` / `%%%`.
    fn is_block_fence(&self, fence: char) -> bool {
        if self.peek() != Some(fence)
            || self.peek2() != Some(fence)
            || self.chars.get(self.pos + 2).copied() != Some(fence)
        {
            return false;
        }
        // After the three fence chars, only whitespace until the newline/EOF.
        let mut i = self.pos + 3;
        while let Some(&c) = self.chars.get(i) {
            if c == '\n' || c == '\r' {
                return true;
            }
            if c != ' ' && c != '\t' {
                return false;
            }
            i += 1;
        }
        true
    }

    fn skip_block_comment(&mut self) -> Result<()> {
        let open = self.line;
        let open_start = self.byte_pos();
        // Consume the opening `###` line.
        self.consume_to_newline();
        loop {
            if self.peek().is_none() {
                // Point at the opening fence, not the whole runaway block.
                return Err(Error::at_span(
                    open,
                    (open_start, open_start + 3),
                    "unterminated `###` block comment",
                ));
            }
            // A line whose trimmed content is exactly `###` closes the block.
            if self.at_line_start_fence('#') {
                self.consume_to_newline();
                return Ok(());
            }
            self.consume_to_newline();
        }
    }

    /// At the current position (start of a line, after leading ws), is the line
    /// exactly `fence`×3?
    fn at_line_start_fence(&mut self, fence: char) -> bool {
        let save = self.pos;
        while matches!(self.peek(), Some(' ' | '\t')) {
            self.pos += 1;
        }
        let is_fence = self.is_block_fence(fence);
        self.pos = save;
        is_fence
    }

    fn consume_to_newline(&mut self) {
        while let Some(c) = self.peek() {
            if c == '\n' || c == '\r' {
                self.bump();
                if c == '\r' && self.peek() == Some('\n') {
                    self.bump();
                }
                break;
            }
            self.bump();
        }
    }

    fn lex_newline(&mut self) {
        let start = self.byte_pos();
        let line = self.line;
        // Consume the line break (CRLF or LF or CR).
        if self.peek() == Some('\r') {
            self.bump();
        }
        if self.peek() == Some('\n') {
            self.bump();
        }
        // Inside brackets, newlines are whitespace (implicit continuation).
        if self.bracket_depth == 0 && !self.after_continuation_op() {
            self.push(TokenKind::Newline, start, line);
            self.after_value = false;
        }
    }

    /// Does the stream end with a trailing `ContinuationOp`, so this newline is
    /// whitespace instead of a separator (§05 "Statement separation")? Blank and
    /// comment-only lines carry the state over, because neither emits a token.
    fn after_continuation_op(&self) -> bool {
        let Some(last) = self.tokens.last() else {
            return false;
        };
        if last.kind == TokenKind::Caret && self.caret_is_variance_marker() {
            return false;
        }
        is_continuation_op(&last.kind)
    }

    /// Is the trailing `^` the upper-variance marker of an axis name (`.mu^`)
    /// rather than the power operator (§05 axis names)? Three conditions, all
    /// needed: adjacent `Dot Name ^` spans, because the marker must follow the
    /// name immediately; and a `.` that opens an axis label rather than a field
    /// access, which the parser reads off the same position (a leading `.name`
    /// is an axis, a `.name` after a value is postfix field access). So `a.b^`
    /// ends on the power operator and continues the line. The lower marker needs
    /// no check: a trailing `_` lexes as part of the name.
    fn caret_is_variance_marker(&self) -> bool {
        let [dot, name, caret] = match self.tokens.as_slice() {
            [.., a, b, c] => [a, b, c],
            _ => return false,
        };
        let adjacent =
            dot.kind == TokenKind::Dot && name.start == dot.end && caret.start == name.end;
        adjacent && matches!(name.kind, TokenKind::Name(_)) && !self.dot_follows_a_value()
    }

    /// Could the token before the trailing `Dot Name ^` end an expression? Then
    /// the `.` is field access, not an axis label.
    fn dot_follows_a_value(&self) -> bool {
        let Some(before) = self.tokens.len().checked_sub(4).map(|i| &self.tokens[i]) else {
            return false;
        };
        matches!(
            before.kind,
            TokenKind::Number(_)
                | TokenKind::Str(_)
                | TokenKind::Name(_)
                | TokenKind::RParen
                | TokenKind::RBracket
        )
    }

    fn push(&mut self, kind: TokenKind, start: u32, line: u32) {
        let end = self.byte_pos();
        // Track whether this token can end an expression (a value).
        self.after_value = matches!(
            kind,
            TokenKind::Number(_)
                | TokenKind::Str(_)
                | TokenKind::Name(_)
                | TokenKind::RParen
                | TokenKind::RBracket
        );
        self.tokens.push(Token {
            kind,
            start,
            end,
            line,
        });
    }

    fn lex_token(&mut self, c: char) -> Result<()> {
        let start = self.byte_pos();
        let line = self.line;
        match c {
            '0'..='9' => return self.lex_number(start, line),
            '"' => return self.lex_string(start, line),
            c if c == '_' || c.is_ascii_alphabetic() => return self.lex_name(start, line),
            '.' => return self.lex_dot(start, line),
            '(' => {
                self.bump();
                self.bracket_depth += 1;
                self.push(TokenKind::LParen, start, line);
            }
            ')' => {
                self.bump();
                self.bracket_depth -= 1;
                self.push(TokenKind::RParen, start, line);
            }
            '[' => {
                self.bump();
                self.bracket_depth += 1;
                self.push(TokenKind::LBracket, start, line);
            }
            ']' => {
                self.bump();
                self.bracket_depth -= 1;
                self.push(TokenKind::RBracket, start, line);
            }
            ',' => {
                self.bump();
                self.push(TokenKind::Comma, start, line);
            }
            ';' => {
                self.bump();
                self.push(TokenKind::Semi, start, line);
            }
            '+' => {
                self.bump();
                self.push(TokenKind::Plus, start, line);
            }
            '*' => {
                self.bump();
                self.push(TokenKind::Star, start, line);
            }
            '/' => {
                self.bump();
                self.push(TokenKind::Slash, start, line);
            }
            '^' => {
                self.bump();
                self.push(TokenKind::Caret, start, line);
            }
            '~' => {
                self.bump();
                self.push(TokenKind::Tilde, start, line);
            }
            '=' => {
                self.bump();
                let k = if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::EqEq
                } else {
                    TokenKind::Assign
                };
                self.push(k, start, line);
            }
            ':' => {
                self.bump();
                let k = if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::Walrus
                } else {
                    TokenKind::Colon
                };
                self.push(k, start, line);
            }
            '-' => {
                self.bump();
                let k = if self.peek() == Some('>') {
                    self.bump();
                    TokenKind::Arrow
                } else {
                    TokenKind::Minus
                };
                self.push(k, start, line);
            }
            '<' => {
                self.bump();
                let k = if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::Le
                } else {
                    TokenKind::Lt
                };
                self.push(k, start, line);
            }
            '>' => {
                self.bump();
                let k = if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::Ge
                } else {
                    TokenKind::Gt
                };
                self.push(k, start, line);
            }
            '!' => {
                self.bump();
                let k = if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                };
                self.push(k, start, line);
            }
            '&' => {
                self.bump();
                if self.peek() == Some('&') {
                    self.bump();
                    self.push(TokenKind::AmpAmp, start, line);
                } else {
                    return Err(self.err_span(start, line, "unexpected `&` (did you mean `&&`?)"));
                }
            }
            '|' => {
                self.bump();
                if self.peek() == Some('|') {
                    self.bump();
                    self.push(TokenKind::PipePipe, start, line);
                } else {
                    return Err(self.err_span(start, line, "unexpected `|` (did you mean `||`?)"));
                }
            }
            other => {
                return Err(self.err_span(start, line, format!("unexpected character `{other}`")));
            }
        }
        Ok(())
    }

    /// `.` is overloaded: dot-call `.(`, a leading-dot real (`.5`), a dotted
    /// broadcast operator (`.+`, `.==`, …), or the plain field/axis dot.
    fn lex_dot(&mut self, start: u32, line: u32) -> Result<()> {
        match self.peek2() {
            Some('(') => {
                self.bump();
                self.bump();
                self.bracket_depth += 1;
                self.push(TokenKind::DotLParen, start, line);
                Ok(())
            }
            Some(d) if d.is_ascii_digit() => self.lex_number(start, line),
            Some(op) if is_op_start(op) => {
                self.bump(); // consume '.'
                self.lex_dotted_op(op, start, line)
            }
            _ => {
                self.bump();
                self.push(TokenKind::Dot, start, line);
                Ok(())
            }
        }
    }

    fn lex_dotted_op(&mut self, op: char, start: u32, line: u32) -> Result<()> {
        let kind = match op {
            '+' => {
                self.bump();
                TokenKind::DotPlus
            }
            '-' => {
                self.bump();
                TokenKind::DotMinus
            }
            '*' => {
                self.bump();
                TokenKind::DotStar
            }
            '/' => {
                self.bump();
                TokenKind::DotSlash
            }
            '^' => {
                self.bump();
                TokenKind::DotCaret
            }
            '<' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::DotLe
                } else {
                    TokenKind::DotLt
                }
            }
            '>' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::DotGe
                } else {
                    TokenKind::DotGt
                }
            }
            '=' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::DotEqEq
                } else {
                    return Err(self.err_span(start, line, "`.=` is not an operator"));
                }
            }
            '!' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::DotBangEq
                } else {
                    TokenKind::DotBang
                }
            }
            '&' => {
                self.bump();
                if self.peek() == Some('&') {
                    self.bump();
                    TokenKind::DotAmpAmp
                } else {
                    return Err(self.err_span(start, line, "`.&` is not an operator"));
                }
            }
            '|' => {
                self.bump();
                if self.peek() == Some('|') {
                    self.bump();
                    TokenKind::DotPipePipe
                } else {
                    return Err(self.err_span(start, line, "`.|` is not an operator"));
                }
            }
            _ => return Err(self.err_span(start, line, format!("`.{op}` is not an operator"))),
        };
        self.push(kind, start, line);
        Ok(())
    }

    fn lex_number(&mut self, start: u32, line: u32) -> Result<()> {
        let begin = self.pos;

        // Hex integer `0xF7`.
        if self.peek() == Some('0') && matches!(self.peek2(), Some('x' | 'X')) {
            self.bump();
            self.bump();
            while matches!(self.peek(), Some(c) if c.is_ascii_hexdigit() || c == '_') {
                self.bump();
            }
            let text: String = self.chars[begin..self.pos].iter().collect();
            if !valid_separated_digits(&self.chars[begin + 2..self.pos], |c| c.is_ascii_hexdigit())
            {
                return Err(self.err_span(start, line, format!("invalid hex integer `{text}`")));
            }
            let digits: String = text[2..].chars().filter(|&c| c != '_').collect();
            let v = Scalar::integer_magnitude(&digits, true).ok_or_else(|| {
                self.err_span(start, line, format!("invalid hex integer `{text}`"))
            })?;
            self.push(TokenKind::Number(v), start, line);
            return Ok(());
        }

        let mut is_real = false;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '_') {
            self.bump();
        }
        let integer_end = self.pos;
        if integer_end > begin
            && !valid_separated_digits(&self.chars[begin..integer_end], |c| c.is_ascii_digit())
        {
            let text: String = self.chars[begin..integer_end].iter().collect();
            return Err(self.err_span(start, line, format!("invalid integer literal `{text}`")));
        }
        if self.peek() == Some('.') {
            is_real = true;
            self.bump();
            let fraction_begin = self.pos;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '_') {
                self.bump();
            }
            if self.pos > fraction_begin
                && !valid_separated_digits(&self.chars[fraction_begin..self.pos], |c| {
                    c.is_ascii_digit()
                })
            {
                let text: String = self.chars[begin..self.pos].iter().collect();
                return Err(self.err_span(start, line, format!("invalid real literal `{text}`")));
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            is_real = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            let exponent_begin = self.pos;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '_') {
                self.bump();
            }
            if !valid_separated_digits(&self.chars[exponent_begin..self.pos], |c| {
                c.is_ascii_digit()
            }) {
                let text: String = self.chars[begin..self.pos].iter().collect();
                return Err(self.err_span(start, line, format!("invalid real literal `{text}`")));
            }
        }

        let text: String = self.chars[begin..self.pos].iter().collect();
        let cleaned: String = text.chars().filter(|&c| c != '_').collect();
        let scalar = if is_real {
            Scalar::real_magnitude(&cleaned)
        } else {
            Scalar::integer_magnitude(&cleaned, false)
        }
        .ok_or_else(|| self.err_span(start, line, format!("invalid numeric literal `{text}`")))?;
        self.push(TokenKind::Number(scalar), start, line);
        Ok(())
    }

    fn lex_string(&mut self, start: u32, line: u32) -> Result<()> {
        self.bump(); // opening quote
        let mut s = String::new();
        loop {
            match self.bump() {
                Some('"') => {
                    self.push(TokenKind::Str(s), start, line);
                    return Ok(());
                }
                Some('\\') => match self.bump() {
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some('r') => s.push('\r'),
                    Some('0') => s.push('\0'),
                    Some(o) => {
                        return Err(self.err_span(
                            start,
                            line,
                            format!("invalid string escape `\\{o}`"),
                        ));
                    }
                    None => return Err(self.err_span(start, line, "unterminated string")),
                },
                Some(c) => s.push(c),
                None => return Err(self.err_span(start, line, "unterminated string")),
            }
        }
    }

    fn lex_name(&mut self, start: u32, line: u32) -> Result<()> {
        let begin = self.pos;
        while matches!(self.peek(), Some(c) if c == '_' || c.is_ascii_alphanumeric()) {
            self.bump();
        }
        let name: String = self.chars[begin..self.pos].iter().collect();
        self.push(TokenKind::Name(name), start, line);
        Ok(())
    }

    fn lex_doc(&mut self) -> Result<()> {
        let start = self.byte_pos();
        let line = self.line;
        let is_block = self.opens_doc_block();

        if is_block {
            self.bump();
            self.bump();
            self.bump();
            let tag = self.read_doc_tag();
            if tag.is_none() {
                self.reject_unknown_doc_tag(start, line)?;
            }
            self.consume_to_newline(); // ignore the rest of the opening line
            let mut lines = Vec::new();
            loop {
                if self.peek().is_none() {
                    // Point at the opening fence, not the whole runaway block.
                    return Err(Error::at_span(
                        line,
                        (start, start + 3),
                        "unterminated `%%%` doc block",
                    ));
                }
                if self.at_line_start_fence('%') {
                    self.consume_to_newline();
                    break;
                }
                let lstart = self.pos;
                while !matches!(self.peek(), Some('\n' | '\r') | None) {
                    self.bump();
                }
                let text: String = self.chars[lstart..self.pos].iter().collect();
                lines.push(text);
                self.consume_to_newline();
            }
            self.push(
                TokenKind::Doc(Doc {
                    tag,
                    lines,
                    trailing: false,
                }),
                start,
                line,
            );
            return Ok(());
        }

        // Single-line `% …` (or `%md …`), running to the end of the line; a `;` is
        // doc text.
        let trailing = self.after_value;
        self.bump(); // %
        let tag = self.read_doc_tag();
        if tag.is_none() {
            self.reject_unknown_doc_tag(start, line)?;
        }
        let cstart = self.pos;
        while !matches!(self.peek(), Some('\n' | '\r') | None) {
            self.bump();
        }
        let raw: String = self.chars[cstart..self.pos].iter().collect();
        let text = raw.trim().to_string();
        self.push(
            TokenKind::Doc(Doc {
                tag,
                lines: vec![text],
                trailing,
            }),
            start,
            line,
        );
        Ok(())
    }

    /// Does a `%%%` doc block open at the current position?
    fn opens_doc_block(&self) -> bool {
        // §05 `DocBlock ::= HWS* "%%%" MarkupTag? HWS* Newline`: the fence starts
        // its line and only a tag and horizontal whitespace follow it. Any other
        // `%%%` line is a `DocLine`, as `### text` is a `LineComment`. An unknown
        // tag still opens the block, so that it is refused rather than read as text.
        if self.chars.get(self.pos..self.pos + 3) != Some(&['%'; 3][..]) {
            return false;
        }
        let line_start = self.chars[..self.pos]
            .iter()
            .rev()
            .find(|&&c| c != ' ' && c != '\t')
            .is_none_or(|&c| c == '\n' || c == '\r');
        let mut i = self.pos + 3;
        while self
            .chars
            .get(i)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
        {
            i += 1;
        }
        while matches!(self.chars.get(i), Some(' ' | '\t')) {
            i += 1;
        }
        line_start && matches!(self.chars.get(i), None | Some('\n' | '\r'))
    }

    /// Recognize an optional `md` / `typ` markup tag immediately after the
    /// leading `%` / `%%%` (no intervening space). Consumes the tag and one
    /// separating space if present.
    fn read_doc_tag(&mut self) -> Option<String> {
        for tag in ["md", "typ"] {
            let tag_chars: Vec<char> = tag.chars().collect();
            if self.chars[self.pos..].starts_with(&tag_chars[..]) {
                let after = self.chars.get(self.pos + tag_chars.len()).copied();
                if matches!(after, None | Some(' ' | '\t' | '\n' | '\r' | ';')) {
                    for _ in 0..tag_chars.len() {
                        self.bump();
                    }
                    if self.peek() == Some(' ') {
                        self.bump();
                    }
                    return Some(tag.to_string());
                }
            }
        }
        None
    }

    fn reject_unknown_doc_tag(&mut self, start: u32, line: u32) -> Result<()> {
        if !self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
            return Ok(());
        }
        let tag_start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_alphanumeric()) {
            self.bump();
        }
        let tag: String = self.chars[tag_start..self.pos].iter().collect();
        Err(self.err_span(
            start,
            line,
            format!("unrecognized documentation markup tag `{tag}`"),
        ))
    }
}

fn valid_separated_digits(run: &[char], is_digit: impl Fn(char) -> bool) -> bool {
    !run.is_empty()
        && run.iter().enumerate().all(|(i, &c)| {
            is_digit(c)
                || (c == '_'
                    && i > 0
                    && i + 1 < run.len()
                    && is_digit(run[i - 1])
                    && is_digit(run[i + 1]))
        })
}

/// The `ContinuationOp` set of spec §05: every infix binary operator, the
/// lambda arrow, and the binding operators. The unary-only `!` / `.!` and the
/// field/axis `.` are excluded.
fn is_continuation_op(kind: &TokenKind) -> bool {
    match kind {
        TokenKind::Plus
        | TokenKind::Minus
        | TokenKind::Star
        | TokenKind::Slash
        | TokenKind::Caret
        | TokenKind::Lt
        | TokenKind::Gt
        | TokenKind::EqEq
        | TokenKind::BangEq
        | TokenKind::Le
        | TokenKind::Ge
        | TokenKind::AmpAmp
        | TokenKind::PipePipe
        | TokenKind::DotPlus
        | TokenKind::DotMinus
        | TokenKind::DotStar
        | TokenKind::DotSlash
        | TokenKind::DotCaret
        | TokenKind::DotLt
        | TokenKind::DotGt
        | TokenKind::DotEqEq
        | TokenKind::DotBangEq
        | TokenKind::DotLe
        | TokenKind::DotGe
        | TokenKind::DotAmpAmp
        | TokenKind::DotPipePipe
        | TokenKind::Arrow
        | TokenKind::Assign
        | TokenKind::Tilde
        | TokenKind::Walrus
        | TokenKind::Colon => true,
        // `in` is a CompOp the lexer sees as a plain name (§05 reserved words).
        TokenKind::Name(n) => n == "in",
        _ => false,
    }
}

fn is_op_start(c: char) -> bool {
    matches!(
        c,
        '+' | '-' | '*' | '/' | '^' | '<' | '>' | '=' | '!' | '&' | '|'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(input: &str) -> Vec<TokenKind> {
        tokenize(input)
            .unwrap()
            .into_iter()
            .map(|t| t.kind)
            .filter(|k| *k != TokenKind::Eof)
            .collect()
    }

    #[test]
    fn numbers_and_names() {
        assert_eq!(
            kinds("x = 3.5"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Real(3.5))
            ]
        );
        assert_eq!(kinds("0xF7"), vec![TokenKind::Number(Scalar::Int(0xF7))]);
        assert_eq!(kinds("1_000"), vec![TokenKind::Number(Scalar::Int(1000))]);
    }

    #[test]
    fn numeric_separators_must_join_digits() {
        for malformed in ["1__2", "1_", "0x_FF", "0xFF_", "1._2", "1e_2"] {
            assert!(
                tokenize(malformed).is_err(),
                "malformed numeric literal must be refused: {malformed}"
            );
        }

        assert_eq!(kinds("0xF_F"), vec![TokenKind::Number(Scalar::Int(255))]);
        assert_eq!(kinds("1.2_5"), vec![TokenKind::Number(Scalar::Real(1.25))]);
        assert_eq!(kinds("1e1_0"), vec![TokenKind::Number(Scalar::Real(1e10))]);
    }

    #[test]
    fn operators_and_dotted() {
        assert_eq!(
            kinds("a .+ b"),
            vec![
                TokenKind::Name("a".into()),
                TokenKind::DotPlus,
                TokenKind::Name("b".into())
            ]
        );
        assert_eq!(
            kinds("a ^ b == c"),
            vec![
                TokenKind::Name("a".into()),
                TokenKind::Caret,
                TokenKind::Name("b".into()),
                TokenKind::EqEq,
                TokenKind::Name("c".into())
            ]
        );
    }

    #[test]
    fn newlines_only_at_depth_zero() {
        // Newline inside `(` is continuation; at depth 0 it separates.
        assert_eq!(
            kinds("f(a,\n b)\nx"),
            vec![
                TokenKind::Name("f".into()),
                TokenKind::LParen,
                TokenKind::Name("a".into()),
                TokenKind::Comma,
                TokenKind::Name("b".into()),
                TokenKind::RParen,
                TokenKind::Newline,
                TokenKind::Name("x".into()),
            ]
        );
    }

    #[test]
    fn trailing_operator_joins_the_next_line() {
        // §05 "Statement separation": at depth 0 a newline after a
        // `ContinuationOp` is whitespace.
        for op in [
            "+", "-", "*", "/", "^", "<", ">=", "==", "!=", ".+", ".*", ".==", "&&", "||", ".&&",
            "in", "->", "=", "~", ":=", ":",
        ] {
            let src = format!("x {op}\ny");
            assert!(
                !kinds(&src).contains(&TokenKind::Newline),
                "trailing `{op}` should continue the line"
            );
        }
    }

    #[test]
    fn semicolon_still_separates_after_a_trailing_operator() {
        // §05 names only newlines in the continuation rule; `;` stays a hard
        // statement separator even directly after a `ContinuationOp`.
        assert_eq!(
            kinds("x = 1 +;y"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(1)),
                TokenKind::Plus,
                TokenKind::Semi,
                TokenKind::Name("y".into()),
            ]
        );
    }

    #[test]
    fn blank_and_comment_lines_do_not_end_a_join() {
        assert_eq!(
            kinds("x = a +\n\n # only a comment\n\nb"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Name("a".into()),
                TokenKind::Plus,
                TokenKind::Name("b".into()),
            ]
        );
    }

    #[test]
    fn trailing_comment_does_not_end_a_join() {
        assert_eq!(
            kinds("x = a + # why\nb"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Name("a".into()),
                TokenKind::Plus,
                TokenKind::Name("b".into()),
            ]
        );
    }

    #[test]
    fn axis_variance_caret_is_not_a_continuation_op() {
        // `.mu^` is the upper-variance marker, so the newline still separates.
        assert!(kinds("x = .mu^\ny = 1").contains(&TokenKind::Newline));
        // A `^` not immediately after an axis name is the power operator.
        assert!(!kinds("x = a^\nb").contains(&TokenKind::Newline));
        assert!(!kinds("x = .mu ^\nb").contains(&TokenKind::Newline));
        // A `.name` after a value is field access, so its `^` is the operator.
        assert!(!kinds("x = a.b^\nc").contains(&TokenKind::Newline));
    }

    #[test]
    fn a_semicolon_stays_a_hard_separator() {
        // §05 makes `;` and a newline equivalent separators, but only a NEWLINE
        // after a `ContinuationOp` is whitespace. A depth-0 `;` still separates,
        // so `x = 1 +; y = 2` is a parse error rather than a continuation.
        assert_eq!(
            kinds("x = 1 +; y = 2"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(1)),
                TokenKind::Plus,
                TokenKind::Semi,
                TokenKind::Name("y".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(2)),
            ]
        );
    }

    #[test]
    fn leading_operator_does_not_join() {
        assert!(kinds("x = a\n* b").contains(&TokenKind::Newline));
    }

    #[test]
    fn comments_discarded() {
        assert_eq!(
            kinds("x = 1 # comment\ny = 2"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(1)),
                TokenKind::Newline,
                TokenKind::Name("y".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(2)),
            ]
        );
    }

    fn docs(input: &str) -> Vec<Doc> {
        tokenize(input)
            .unwrap()
            .into_iter()
            .filter_map(|t| match t.kind {
                TokenKind::Doc(d) => Some(d),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn unknown_documentation_markup_is_rejected() {
        for source in ["%rst text\nx = 1", "%%%rst\ntext\n%%%\nx = 1"] {
            let error = tokenize(source).unwrap_err();
            assert!(error.message.contains("markup tag `rst`"), "got: {error}");
        }
        assert_eq!(docs("% rest\nx = 1")[0].lines, ["rest"]);
    }

    // §05 `DocBlock ::= HWS* "%%%" MarkupTag? HWS* Newline`. Any other `%%%`
    // line is a `DocLine`, so it must not open a block and swallow the lines
    // below it.
    #[test]
    fn a_doc_fence_with_text_is_a_single_line_doc() {
        let got = docs("%%% Prior mean\nmu = 0.0\n%%%md note\nsigma = 1.0\n");
        let lines: Vec<_> = got
            .iter()
            .map(|d| (d.tag.clone(), d.lines.clone()))
            .collect();
        assert_eq!(
            lines,
            [
                (None, vec!["%% Prior mean".to_string()]),
                (None, vec!["%%md note".to_string()]),
            ]
        );
        assert!(kinds("%%% Prior mean\nmu = 0.0\n").contains(&TokenKind::Name("mu".into())));
        let error = tokenize("%%% junk\ntext\n%%%\nx = 1\n").unwrap_err();
        assert_eq!(error.message, "unterminated `%%%` doc block");
        assert_eq!(error.line, 3);
    }

    #[test]
    fn a_doc_fence_opens_only_at_line_start() {
        let got = docs("x = 1 %%%\ny = 2\n");
        assert_eq!(got.len(), 1);
        assert!(got[0].trailing);
        assert_eq!(got[0].lines, ["%%"]);
        assert!(kinds("x = 1 %%%\ny = 2\n").contains(&TokenKind::Name("y".into())));
    }

    #[test]
    fn a_doc_fence_may_carry_a_tag_and_trailing_whitespace() {
        let got = docs("%%%typ  \nline\n%%%\nx = 1\n  %%%\t\nmore\n%%%\ny = 2\n");
        let lines: Vec<_> = got
            .iter()
            .map(|d| (d.tag.clone(), d.lines.clone()))
            .collect();
        assert_eq!(
            lines,
            [
                (Some("typ".to_string()), vec!["line".to_string()]),
                (None, vec!["more".to_string()]),
            ]
        );
    }

    /// A `#` or `%` line ends only at a line break: a `;` inside it is comment text,
    /// not a statement separator (spec §05).
    #[test]
    fn a_semicolon_inside_a_line_comment_is_comment_text() {
        assert_eq!(
            kinds("a = 1.0  # one; b = 2.0"),
            vec![
                TokenKind::Name("a".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Real(1.0)),
            ]
        );
        assert!(kinds("# one; two").is_empty());
        assert!(
            kinds(
                "###
one; two
###
x = 1"
            )
            .contains(&TokenKind::Name("x".into()))
        );
        assert!(
            !kinds(
                "###
one; two
###
x = 1"
            )
            .contains(&TokenKind::Name("two".into()))
        );
    }

    #[test]
    fn a_semicolon_inside_a_doc_line_is_doc_text() {
        let got = docs("% doc; text\nx = 1");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].lines, vec!["doc; text".to_string()]);
        assert!(!kinds("% doc; text\nx = 1").contains(&TokenKind::Name("text".into())));
        let got = docs("%md; text\nx = 1");
        assert_eq!(got[0].tag.as_deref(), Some("md"), "{got:?}");
        assert_eq!(got[0].lines, vec!["; text".to_string()], "{got:?}");
    }

    #[test]
    fn a_cr_terminates_a_line_comment() {
        // §05 `Newline ::= LF | CR | CRLF`, and a LineComment runs to the next
        // newline. A CR that did not terminate the comment swallowed the rest.
        assert_eq!(
            kinds("x = 1 # comment\ry = 2\r"),
            vec![
                TokenKind::Name("x".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(1)),
                TokenKind::Newline,
                TokenKind::Name("y".into()),
                TokenKind::Assign,
                TokenKind::Number(Scalar::Int(2)),
                TokenKind::Newline,
            ]
        );
    }

    #[test]
    fn a_cr_terminates_a_doc_comment_and_keeps_its_text() {
        let got = docs("x = 1 % keep 100% of this\ry = 2\r");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].lines, vec!["keep 100% of this".to_string()]);
        assert!(got[0].trailing);
        assert!(kinds("x = 1 % d\ry = 2\r").contains(&TokenKind::Name("y".into())));
    }

    #[test]
    fn a_cr_only_doc_block_keeps_every_line() {
        let got = docs("%%%\nfirst\rsecond\r%%%\rx = 1\r");
        assert_eq!(got.len(), 1);
        assert_eq!(
            got[0].lines,
            vec!["first".to_string(), "second".to_string()]
        );
    }

    #[test]
    fn a_crlf_pair_counts_one_line() {
        let toks = tokenize("x = 1\r\ny = 2\r\nz = 3").unwrap();
        let z = toks
            .iter()
            .find(|t| t.kind == TokenKind::Name("z".into()))
            .unwrap();
        assert_eq!(z.line, 3);
        // A lone CR opens a line just the same.
        let toks = tokenize("x = 1\ry = 2\rz = 3").unwrap();
        let z = toks
            .iter()
            .find(|t| t.kind == TokenKind::Name("z".into()))
            .unwrap();
        assert_eq!(z.line, 3);
    }

    #[test]
    fn dot_call_and_field() {
        assert_eq!(
            kinds("f.(x)"),
            vec![
                TokenKind::Name("f".into()),
                TokenKind::DotLParen,
                TokenKind::Name("x".into()),
                TokenKind::RParen
            ]
        );
        assert_eq!(
            kinds("r.field"),
            vec![
                TokenKind::Name("r".into()),
                TokenKind::Dot,
                TokenKind::Name("field".into())
            ]
        );
    }
}
