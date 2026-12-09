const TOKEN_PATTERN = /(\[S\d+(?:\s*(?:,|;|and)\s*S\d+)*\]|\*\*[^*]+\*\*)/g;
const CITATION_BLOCK = /^\[S\d+(?:\s*(?:,|;|and)\s*S\d+)*\]$/;

export function parseCitedLine(line) {
  return line.split(TOKEN_PATTERN).filter(Boolean).map((part) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return { type: 'strong', text: part.slice(2, -2) };
    }
    if (CITATION_BLOCK.test(part)) {
      const ids = part.match(/S\d+/g) || [];
      return { type: 'citations', ids, raw: part };
    }
    return { type: 'text', text: part };
  });
}
