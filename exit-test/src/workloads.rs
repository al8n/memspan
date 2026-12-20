//! Workloads, shapes, sizes and input corpora for the P3 exit test.

/// Standard sizes for `single` and `scan_all` shapes.
pub const SIZES: [usize; 6] = [16, 32, 64, 256, 4096, 65536];

/// Nominal size label for `header_block` (~700 B request head repeated to ~64 KiB).
pub const HEADER_BLOCK_SIZE: usize = 65536;

/// Full 8-byte delimiter set from fulmar (`b"\r\n:,;=\"\\"`).
pub const DELIMS: [u8; 8] = *b"\r\n:,;=\"\\";

/// Fixed 20-line HTTP/1.1 request head (~700 B), repeated to ~64 KiB in `header_block`.
pub const HEADER_BLOCK_TEMPLATE: &[u8] = b"\
Host: api.example.com:8443\r\n\
User-Agent: fulmar-client/0.1.0 (x86_64-linux)\r\n\
Accept: text/html,application/xhtml+xml,application/xml;q=0.9\r\n\
Accept-Language: en-US,en;q=0.9\r\n\
Accept-Encoding: gzip, deflate, br\r\n\
Connection: keep-alive\r\n\
Cache-Control: max-age=0\r\n\
Content-Type: application/json; charset=utf-8\r\n\
Content-Length: 4096\r\n\
Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\r\n\
X-Request-Id: req_01JFK8Z9P2Q4R6T8V0W2Y4\r\n\
X-Forwarded-For: 192.0.2.10, 198.51.100.42\r\n\
X-Forwarded-Proto: https\r\n\
X-Custom-Header: alpha=1; beta=\"two\\\\three\"\r\n\
Origin: https://app.example.com\r\n\
Referer: https://app.example.com/dashboard?tab=overview\r\n\
Cookie: session=abc123; theme=dark; csrftoken=xyz789\r\n\
If-None-Match: \"v1-etag-0042\"\r\n\
Upgrade-Insecure-Requests: 1\r\n\
TE: trailers\r\n";

/// Field spans within one 20-line `HEADER_BLOCK_TEMPLATE`.
#[derive(Clone, Copy, Debug)]
pub struct HeaderField {
  pub line_start: usize,
  pub name_start: usize,
  pub value_start: usize,
  pub value_end: usize,
}

/// Parses `HEADER_BLOCK_TEMPLATE` into its 20 line/name/value spans.
pub fn parse_header_template() -> Vec<HeaderField> {
  let mut fields = Vec::with_capacity(20);
  let mut pos = 0;
  while pos < HEADER_BLOCK_TEMPLATE.len() {
    let rel_crlf = HEADER_BLOCK_TEMPLATE[pos..]
      .windows(2)
      .position(|w| w == b"\r\n")
      .expect("header line ends with CRLF");
    let line_end = pos + rel_crlf;
    let rel_colon = HEADER_BLOCK_TEMPLATE[pos..line_end]
      .iter()
      .position(|&b| b == b':')
      .expect("header line has colon");
    let name_start = pos;
    let name_end = pos + rel_colon;
    let mut value_start = name_end + 1;
    while value_start < line_end && HEADER_BLOCK_TEMPLATE[value_start] == b' ' {
      value_start += 1;
    }
    fields.push(HeaderField {
      line_start: pos,
      name_start,
      value_start,
      value_end: line_end,
    });
    pos = line_end + 2;
  }
  assert_eq!(fields.len(), 20);
  fields
}

/// Workload identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadId {
  Delim(usize),
  Tchar,
  FieldContent,
  Ascii,
  UntilOrNonAscii,
  GraphqlIgnored,
  QuoteOrEscape,
  CommentNewline,
  Spaces,
  PrettyJson,
  Boundary3Bytes,
  Boundary4Bytes,
  Boundary2Ranges,
  Boundary1Byte1Range,
  BoundaryUniversal9,
  DispatchDelim(usize),
  DispatchTchar,
  DispatchFieldContent,
  DispatchAscii,
  DispatchUntilOrNonAscii,
}

impl WorkloadId {
  pub const ALL: [WorkloadId; 31] = [
    WorkloadId::Delim(1),
    WorkloadId::Delim(2),
    WorkloadId::Delim(3),
    WorkloadId::Delim(4),
    WorkloadId::Delim(5),
    WorkloadId::Delim(6),
    WorkloadId::Delim(7),
    WorkloadId::Delim(8),
    WorkloadId::Tchar,
    WorkloadId::FieldContent,
    WorkloadId::Ascii,
    WorkloadId::UntilOrNonAscii,
    WorkloadId::GraphqlIgnored,
    WorkloadId::QuoteOrEscape,
    WorkloadId::CommentNewline,
    WorkloadId::Spaces,
    WorkloadId::PrettyJson,
    WorkloadId::Boundary3Bytes,
    WorkloadId::Boundary4Bytes,
    WorkloadId::Boundary2Ranges,
    WorkloadId::Boundary1Byte1Range,
    WorkloadId::BoundaryUniversal9,
    WorkloadId::DispatchDelim(4),
    WorkloadId::DispatchDelim(5),
    WorkloadId::DispatchDelim(6),
    WorkloadId::DispatchDelim(7),
    WorkloadId::DispatchDelim(8),
    WorkloadId::DispatchTchar,
    WorkloadId::DispatchFieldContent,
    WorkloadId::DispatchAscii,
    WorkloadId::DispatchUntilOrNonAscii,
  ];

  pub const fn name(self) -> &'static str {
    match self {
      WorkloadId::Delim(1) => "delim_1",
      WorkloadId::Delim(2) => "delim_2",
      WorkloadId::Delim(3) => "delim_3",
      WorkloadId::Delim(4) => "delim_4",
      WorkloadId::Delim(5) => "delim_5",
      WorkloadId::Delim(6) => "delim_6",
      WorkloadId::Delim(7) => "delim_7",
      WorkloadId::Delim(8) => "delim_8",
      WorkloadId::Delim(_) => unreachable!(),
      WorkloadId::Tchar => "tchar",
      WorkloadId::FieldContent => "field_content",
      WorkloadId::Ascii => "ascii",
      WorkloadId::UntilOrNonAscii => "until_or_non_ascii",
      WorkloadId::GraphqlIgnored => "graphql_ignored",
      WorkloadId::QuoteOrEscape => "quote_or_escape",
      WorkloadId::CommentNewline => "comment_newline",
      WorkloadId::Spaces => "spaces",
      WorkloadId::PrettyJson => "pretty_json",
      WorkloadId::Boundary3Bytes => "boundary_3b",
      WorkloadId::Boundary4Bytes => "boundary_4b",
      WorkloadId::Boundary2Ranges => "boundary_2r",
      WorkloadId::Boundary1Byte1Range => "boundary_1b1r",
      WorkloadId::BoundaryUniversal9 => "boundary_univ9",
      WorkloadId::DispatchDelim(4) => "dispatch_delim_4",
      WorkloadId::DispatchDelim(5) => "dispatch_delim_5",
      WorkloadId::DispatchDelim(6) => "dispatch_delim_6",
      WorkloadId::DispatchDelim(7) => "dispatch_delim_7",
      WorkloadId::DispatchDelim(8) => "dispatch_delim_8",
      WorkloadId::DispatchDelim(_) => unreachable!(),
      WorkloadId::DispatchTchar => "dispatch_tchar",
      WorkloadId::DispatchFieldContent => "dispatch_field_content",
      WorkloadId::DispatchAscii => "dispatch_ascii",
      WorkloadId::DispatchUntilOrNonAscii => "dispatch_until_or_non_ascii",
    }
  }

  pub fn parse(s: &str) -> Result<Self, String> {
    Self::ALL
      .into_iter()
      .find(|w| w.name() == s)
      .ok_or_else(|| format!("unknown workload `{s}`"))
  }

  pub fn shapes(self) -> &'static [Shape] {
    match self {
      WorkloadId::Delim(_) | WorkloadId::Tchar | WorkloadId::FieldContent => {
        &[Shape::Single, Shape::ScanAll, Shape::HeaderBlock]
      }
      WorkloadId::Ascii | WorkloadId::UntilOrNonAscii => &[Shape::Single, Shape::HeaderBlock],
      WorkloadId::GraphqlIgnored
      | WorkloadId::QuoteOrEscape
      | WorkloadId::CommentNewline
      | WorkloadId::Spaces
      | WorkloadId::PrettyJson => &[Shape::ScanAll],
      WorkloadId::Boundary3Bytes
      | WorkloadId::Boundary4Bytes
      | WorkloadId::Boundary2Ranges
      | WorkloadId::Boundary1Byte1Range
      | WorkloadId::BoundaryUniversal9 => &[Shape::Single],
      WorkloadId::DispatchDelim(_)
      | WorkloadId::DispatchTchar
      | WorkloadId::DispatchFieldContent
      | WorkloadId::DispatchAscii
      | WorkloadId::DispatchUntilOrNonAscii => &[Shape::HeaderBlock],
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
  Single,
  ScanAll,
  HeaderBlock,
}

impl Shape {
  pub const fn name(self) -> &'static str {
    match self {
      Shape::Single => "single",
      Shape::ScanAll => "scan_all",
      Shape::HeaderBlock => "header_block",
    }
  }

  pub fn sizes(self) -> &'static [usize] {
    match self {
      Shape::Single | Shape::ScanAll => &SIZES,
      Shape::HeaderBlock => &[HEADER_BLOCK_SIZE],
    }
  }
}

pub struct HeaderBlockData {
  pub buffer: Vec<u8>,
  pub block_len: usize,
  pub fields: Vec<HeaderField>,
}

pub enum InputData {
  Bytes(Vec<u8>),
  Header(HeaderBlockData),
}

fn repeat_to_len(fragment: &[u8], target_len: usize) -> Vec<u8> {
  let mut out = Vec::with_capacity(target_len + fragment.len());
  while out.len() < target_len {
    out.extend_from_slice(fragment);
  }
  out.truncate(target_len);
  out
}

// ── F3 slice workload fragments and needles ──────────────────────────────────

// Copied from `benches/skip_until.rs:187-208`
pub const GRAPHQL_NEEDLES: [u8; 5] = *b" \t\r\n,";
const GRAPHQL_FRAGMENT: &[u8] = br#"
query GetUser($id: ID!, $limit: Int = 10) {
  user(id: $id) {
    id
    name
    friends(first: $limit, after: null) {
      nodes {
        id
        name
        profile { avatarUrl(size: 64), bio }
      }
    }
  }
}

fragment UserFields on User {
  id
  name
  email
}
"#;

// Copied from `benches/skip_until.rs:261-264`
pub const QUOTE_OR_ESCAPE_NEEDLES: [u8; 2] = *b"\"\\";
const QUOTE_OR_ESCAPE_FRAGMENT: &[u8] =
  br#"name: "Ada Lovelace", bio: "first programmer \"notes\" \\ archive", city: "London"
"#;

// Copied from `benches/skip_until.rs:341-344`
pub const COMMENT_NEWLINE_NEEDLES: [u8; 1] = *b"\n";
const COMMENT_NEWLINE_FRAGMENT: &[u8] =
  br#"# warm cache comment with enough text to scan before newline
# another GraphQL comment that ends at the next line terminator
# short
"#;

// Copied from `benches/skip_while.rs:176-187`
pub const PRETTY_JSON_NEEDLES: [u8; 4] = *b" \t\r\n";
const PRETTY_JSON_FRAGMENT: &[u8] = br#"{
    "id": 42,
    "name": "Ada Lovelace",
    "tags": ["math", "engine", "first"],
    "address": {
        "city": "London",
        "zip":  "NW1"
    },
    "notes": "x"
}
"#;

// Copied from `benches/skip_while.rs:241, 247`
pub const SPACES_NEEDLES: [u8; 1] = *b" ";
const SPACES_FRAGMENT: &[u8] = b"      key=value     # trailing comment with words           \n";

const TCHAR_SCAN_FRAGMENT: &[u8] =
  b"content-type: application/json; charset=utf-8\r\nhost: api.example.com\r\nx-request-id: abc123_def-456\r\n";

const FIELD_CONTENT_SCAN_FRAGMENT: &[u8] =
  b"text/html, application/xhtml+xml; q=0.9\r\nMozilla/5.0 (X11; Linux x86_64)\r\nen-US,en;q=0.9\r\n";

const DELIM_SCAN_FRAGMENT: &[u8] =
  b"Host: example.com\r\nAccept: text/html, application/json; q=0.9\r\nCookie: a=\"1\\2\"\r\n";

pub fn build_input(workload: WorkloadId, shape: Shape, size: usize) -> InputData {
  if shape == Shape::HeaderBlock {
    let fields = parse_header_template();
    let block_len = HEADER_BLOCK_TEMPLATE.len();
    let copies = (HEADER_BLOCK_SIZE / block_len).max(1);
    let mut buffer = Vec::with_capacity(block_len * copies);
    for _ in 0..copies {
      buffer.extend_from_slice(HEADER_BLOCK_TEMPLATE);
    }
    return InputData::Header(HeaderBlockData {
      buffer,
      block_len,
      fields,
    });
  }

  let bytes = match (workload, shape) {
    (WorkloadId::Delim(_), Shape::Single) => {
      let mut buf = vec![b'a'; size];
      if let Some(last) = buf.last_mut() {
        *last = DELIMS[0];
      }
      buf
    }
    (WorkloadId::Delim(_), Shape::ScanAll) => repeat_to_len(DELIM_SCAN_FRAGMENT, size),
    (WorkloadId::Tchar, Shape::Single) => {
      let mut buf = vec![b'a'; size];
      if let Some(last) = buf.last_mut() {
        *last = b':';
      }
      buf
    }
    (WorkloadId::Tchar, Shape::ScanAll) => repeat_to_len(TCHAR_SCAN_FRAGMENT, size),
    (WorkloadId::FieldContent, Shape::Single) => {
      let mut buf = vec![b'x'; size];
      if let Some(last) = buf.last_mut() {
        *last = b'\r';
      }
      buf
    }
    (WorkloadId::FieldContent, Shape::ScanAll) => repeat_to_len(FIELD_CONTENT_SCAN_FRAGMENT, size),
    (WorkloadId::Ascii | WorkloadId::UntilOrNonAscii, Shape::Single) => {
      repeat_to_len(b"http/1.1 200 ok; content-type=text/plain; ", size)
    }
    (WorkloadId::GraphqlIgnored, Shape::ScanAll) => repeat_to_len(GRAPHQL_FRAGMENT, size),
    (WorkloadId::QuoteOrEscape, Shape::ScanAll) => repeat_to_len(QUOTE_OR_ESCAPE_FRAGMENT, size),
    (WorkloadId::CommentNewline, Shape::ScanAll) => repeat_to_len(COMMENT_NEWLINE_FRAGMENT, size),
    (WorkloadId::Spaces, Shape::ScanAll) => repeat_to_len(SPACES_FRAGMENT, size),
    (WorkloadId::PrettyJson, Shape::ScanAll) => repeat_to_len(PRETTY_JSON_FRAGMENT, size),
    (WorkloadId::Boundary3Bytes | WorkloadId::Boundary4Bytes, Shape::Single) => {
      let mut buf = vec![b' '; size];
      if let Some(last) = buf.last_mut() {
        *last = b'a';
      }
      buf
    }
    (WorkloadId::Boundary2Ranges | WorkloadId::Boundary1Byte1Range, Shape::Single) => {
      let mut buf = vec![b'a'; size];
      if let Some(last) = buf.last_mut() {
        *last = b'!';
      }
      buf
    }
    (WorkloadId::BoundaryUniversal9, Shape::Single) => {
      let mut buf = vec![0x11u8; size];
      if let Some(last) = buf.last_mut() {
        *last = 0x89;
      }
      buf
    }
    _ => unreachable!("invalid workload/shape pair"),
  };
  InputData::Bytes(bytes)
}
