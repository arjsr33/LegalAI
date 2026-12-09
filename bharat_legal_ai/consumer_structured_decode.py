"""Constrain a decoder to one bounded, source-bound consumer answer."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import json
import re


class StructuredDecodeError(ValueError):
    """The tokenizer or generated prefix cannot satisfy the wire format."""


@dataclass(frozen=True)
class _Literal:
    remaining: str


@dataclass(frozen=True)
class _Text:
    remaining: int
    nonblank: bool = False


@dataclass(frozen=True)
class _Choice:
    # The alternatives include their closing delimiter, so no complete
    # alternative can be a proper prefix of another one.
    options: tuple


@dataclass(frozen=True)
class _List:
    entries: int


@dataclass(frozen=True)
class _Observations:
    sources: tuple[str, ...]


@dataclass(frozen=True)
class _Anchor:
    sources: tuple[str, ...]


_STATUS = ("draft", "insufficient_evidence", "outside_collection")
_SOURCE_ID = re.compile(r"S[1-9][0-9]*\Z")
_ANCHOR_ID = re.compile(r"S[1-9][0-9]*\.[1-9][0-9]*\Z")
_TEXT_FORBIDDEN = re.compile(r'["\\\[\x00-\x1f\x7f-\x9f]')


def _byte_level_mapping():
    # Qwen's ByteLevel decoder uses GPT2's reversible byte alphabet.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    encoded = {chr(byte): byte for byte in visible}
    encoded.update((chr(256 + offset), byte)
                   for offset, byte in enumerate(byte for byte in range(256) if byte not in visible))
    return encoded


class ByteLevelVocabulary:
    """Read complete UTF-8 pieces from the pinned ByteLevel BPE vocabulary."""

    def __init__(self, tokenizer):
        backend = json.loads(tokenizer.backend_tokenizer.to_str())
        if backend["decoder"]["type"] != "ByteLevel" or backend["model"]["type"] != "BPE":
            raise StructuredDecodeError("The structured decoder requires a ByteLevel BPE tokenizer")
        byte_mapping = _byte_level_mapping()
        pieces = {}
        for spelling, identifier in backend["model"]["vocab"].items():
            try:
                piece = bytes(byte_mapping[char] for char in spelling).decode("utf-8")
            except UnicodeDecodeError:
                # A partial code point is never emitted by itself. The
                # original Unicode quote is rendered from evidence, not here.
                continue
            except KeyError as error:
                raise StructuredDecodeError("Invalid byte alphabet in tokenizer vocabulary") from error
            if piece:
                pieces[identifier] = piece
        self.pieces = pieces
        self.by_text = {piece: identifier for identifier, piece in pieces.items()}
        self.sorted_text = sorted(self.by_text)
        self.plain_text = {identifier: (len(piece), bool(piece.strip()))
                           for identifier, piece in pieces.items() if not _TEXT_FORBIDDEN.search(piece)}
        self.closing_pieces = tuple(identifier for identifier, piece in pieces.items() if '"' in piece)

    @lru_cache(maxsize=4096)
    def overlapping(self, required):
        """Find tokens that match the beginning of an expected literal."""
        prefixes = {self.by_text[required[:end]] for end in range(1, len(required) + 1)
                    if required[:end] in self.by_text}
        index = bisect_left(self.sorted_text, required)
        while index < len(self.sorted_text) and self.sorted_text[index].startswith(required):
            prefixes.add(self.by_text[self.sorted_text[index]])
            index += 1
        return prefixes


def _answer_tail(status):
    observation_section = (_Observations(()),) if status == "draft" else (_Literal("]"),)
    return (
        _Literal(',"missing_facts":['), _List(0),
        _Literal(',"next_steps":['), _List(0),
        _Literal(',"not_established":"'), _Text(320),
        _Literal(',"observations":['), *observation_section,
        _Literal(',"situation":"'), _Text(320), _Literal("}"),
    )


class ConstrainedJSON:
    """Validate model tokens before the renderer resolves selected source IDs."""

    def __init__(self, vocabulary, anchors, prompt_length, eos_token_id):
        self.vocabulary = vocabulary
        self.prompt_length = prompt_length
        self.eos_token_id = eos_token_id
        self.anchors = {}
        for source, selectors in anchors.items():
            if not isinstance(source, str) or not _SOURCE_ID.fullmatch(source):
                raise StructuredDecodeError("Invalid citation source ID")
            for selector in selectors:
                if (not isinstance(selector, str) or not _ANCHOR_ID.fullmatch(selector)
                        or selector.split(".")[0] != source or selector in self.anchors):
                    raise StructuredDecodeError("Quotation anchor does not belong to its source")
                self.anchors[selector] = source
        self.sources = frozenset(self.anchors.values())
        self._closing_cache = {}
        choices = tuple((f'{status}"', _answer_tail(status)) for status in _STATUS
                        if status != "draft" or self.sources)
        self.initial_state = (_Literal('{"status":"'), _Choice(choices))

    def _expand(self, state):
        if not state:
            return state
        node, *tail = state
        if isinstance(node, _List):
            options = [("]", ())]
            if node.entries < 3:
                opening = '"' if not node.entries else ',"'
                options.append((opening, (_Text(160), _List(node.entries + 1))))
            return (_Choice(tuple(options)), *tail)
        if isinstance(node, _Observations):
            options = [("]", ())] if node.sources else []
            if len(node.sources) < 4 and self.sources.difference(node.sources):
                opening = '{' if not node.sources else ',{'
                options.append((opening, (_Literal('"comparison":"'), _Text(280),
                                          _Literal(',"quote":'), _Anchor(node.sources))))
            return (_Choice(tuple(options)), *tail)
        if isinstance(node, _Anchor):
            choices = tuple(
                (f'"{selector}"', (
                    _Literal(f',"source_id":"{source}","source_point":"'), _Text(280), _Literal("}"),
                    _Observations((*node.sources, source)))) for selector, source in self.anchors.items()
                if source not in node.sources
            )
            return (_Choice(choices), *tail)
        return state

    def advance(self, state, piece):
        """Return the next parse state or None when a piece is invalid."""
        while piece:
            if not state:
                return None
            state = self._expand(state)
            node, *tail = state
            if isinstance(node, _Literal):
                size = min(len(node.remaining), len(piece))
                if node.remaining[:size] != piece[:size]:
                    return None
                remainder = node.remaining[size:]
                state = (_Literal(remainder), *tail) if remainder else tuple(tail)
                piece = piece[size:]
            elif isinstance(node, _Choice):
                options = tuple((required[1:], steps) for required, steps in node.options
                                if required.startswith(piece[0]))
                if not options:
                    return None
                if not options[0][0]:
                    state = (*options[0][1], *tail)
                else:
                    state = (_Choice(options), *tail)
                piece = piece[1:]
            else:
                filled, quote, piece = piece.partition('"')
                nonblank = node.nonblank or bool(filled.strip())
                remaining = node.remaining - len(filled)
                if remaining < 0 or _TEXT_FORBIDDEN.search(filled):
                    return None
                if quote:
                    if not nonblank:
                        return None
                    state = tuple(tail)
                else:
                    if remaining == 0 and not nonblank:
                        return None
                    state = (_Text(remaining, nonblank), *tail)
        return state

    def _state_for(self, identifiers):
        state = self.initial_state
        for identifier in identifiers:
            piece = self.vocabulary.pieces.get(identifier)
            if not piece:
                return None
            state = self.advance(state, piece)
            if state is None:
                return None
        return state

    def complete(self, identifiers):
        """Check that the selected token path closes the JSON and emits chat EOS."""
        return bool(identifiers and identifiers[-1] == self.eos_token_id
                    and self._state_for(identifiers[:-1]) == ())

    def _allowed_boundary(self, state):
        """Return valid syntax transitions and tokens that close a free string."""
        if not state:
            return [self.eos_token_id]
        state = self._expand(state)
        node = state[0]
        if isinstance(node, _Text):
            tail = state[1:]
            if tail not in self._closing_cache:
                self._closing_cache[tail] = self._safe_closing_pieces(tail)
            return [identifier for identifier, size, filled in self._closing_cache[tail]
                    if size <= node.remaining and (node.nonblank or filled)]
        elif isinstance(node, _Literal):
            candidates = self.vocabulary.overlapping(node.remaining)
        else:
            candidates = set().union(*(self.vocabulary.overlapping(literal) for literal, _ in node.options))
        return [identifier for identifier in candidates
                if self.advance(state, self.vocabulary.pieces[identifier]) is not None]

    def _safe_closing_pieces(self, tail):
        candidates = []
        for identifier in self.vocabulary.closing_pieces:
            before, _, after = self.vocabulary.pieces[identifier].partition('"')
            if not _TEXT_FORBIDDEN.search(before) and self.advance(tail, after) is not None:
                candidates.append((identifier, len(before), bool(before.strip())))
        return candidates

    def allowed_token_ids(self, identifiers):
        state = self._state_for(identifiers)
        if state is None:
            raise StructuredDecodeError("Generated tokens violate the answer grammar")
        permitted = self._allowed_boundary(state)
        if state and isinstance(state[0], _Text):
            node = state[0]
            permitted.extend(
                identifier for identifier, (size, nonblank) in self.vocabulary.plain_text.items()
                if size <= node.remaining and (node.nonblank or nonblank or size < node.remaining)
            )
        if not permitted:
            raise StructuredDecodeError("The answer grammar has no valid continuation")
        return permitted

    def __call__(self, batch_id, input_ids):
        if batch_id != 0:
            raise StructuredDecodeError("The structured decoder expects one greedy sequence")
        return self.allowed_token_ids(input_ids[self.prompt_length:].tolist())


class JSONLogitsProcessor:
    """Apply the same grammar without transferring the prose vocabulary per token."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.state = decoder.initial_state
        self.previous_length = None
        self._plain_lengths = None
        self._plain_nonblank = None

    def _text_mask(self, scores, node):
        import torch

        if self._plain_lengths is None:
            width = scores.shape[-1]
            lengths = [0] * width
            nonblank = [False] * width
            for identifier, (size, filled) in self.decoder.vocabulary.plain_text.items():
                if identifier < width:
                    lengths[identifier] = size
                    nonblank[identifier] = filled
            self._plain_lengths = torch.tensor(lengths, dtype=torch.int16, device=scores.device)
            self._plain_nonblank = torch.tensor(nonblank, dtype=torch.bool, device=scores.device)
        lengths = self._plain_lengths
        mask = (lengths > 0) & (lengths <= node.remaining)
        if not node.nonblank:
            mask &= self._plain_nonblank | (lengths < node.remaining)
        return mask.unsqueeze(0)

    def __call__(self, input_ids, scores):
        import torch

        length = input_ids.shape[-1]
        if input_ids.shape[0] != 1 or scores.shape[0] != 1:
            raise StructuredDecodeError("The structured decoder expects one greedy sequence")
        if self.previous_length is None:
            if length != self.decoder.prompt_length:
                raise StructuredDecodeError("Generation did not start at the bound prompt length")
        elif length == self.previous_length + 1:
            identifier = input_ids[0, -1].item()
            piece = self.decoder.vocabulary.pieces.get(identifier)
            self.state = self.decoder.advance(self.state, piece) if piece else None
        else:
            raise StructuredDecodeError("Generation did not extend the structured answer by one token")
        self.previous_length = length
        if self.state is None:
            raise StructuredDecodeError("Generated tokens violate the answer grammar")
        boundary = self.decoder._allowed_boundary(self.state)
        if self.state and isinstance(self.state[0], _Text):
            allowed = self._text_mask(scores, self.state[0])
        elif boundary:
            allowed = torch.zeros_like(scores, dtype=torch.bool)
        else:
            raise StructuredDecodeError("The answer grammar has no valid continuation")
        allowed[0, boundary] = True
        return scores.masked_fill(~allowed, -torch.inf)
