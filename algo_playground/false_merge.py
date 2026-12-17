"""False merge tham chiếu phụ thuộc ngữ cảnh trong bộ nhớ agent.

Mô phỏng cơ chế của "My Mom Is Not Your Mom" (arXiv:2612.25673): hai người
nói khác nhau cùng nói "my brother" / "my mom" — cụm từ chỉ quan hệ chỉ có
nghĩa khi gắn với người nói. Bộ nhớ agent khóa fact theo cụm từ bề mặt sẽ
gộp hai thực thể khác nhau thành một (false merge), ghi đè thuộc tính của
người này bằng của người kia, và trả lời hoán đổi (answer swap). Khi câu
nói nêu tên rõ ("my brother Nam") lỗi gần như biến mất — đúng khoảng cách
39/120 vs 3/120 ca mà paper báo cáo trên Graphiti.

Mô hình rút gọn: mỗi speaker có các quan hệ (brother/mother/boss/...), mỗi
quan hệ là một thực thể thật (speaker, relation) với thuộc tính
(city/job/age...). Dòng mention gồm (speaker, relation, phrasing, attribute,
value) với phrasing "relative" ("my brother") hoặc "named" ("my brother
Nam", tên duy nhất theo thực thể). Các store đối chứng:

- PhraseStore: khóa = cụm từ ("my brother") hoặc tên khi nêu tên. Đây là
  store lỗi: mọi speaker dùng chung một thực thể cho mỗi quan hệ.
- SpeakerStore: khóa = (speaker, relation) — oracle, 0 lỗi theo cấu tạo.
- NamedOnlyStore: chỉ chuẩn hóa khi có tên, còn lại khóa cụm từ. Nêu tên
  cứu được phần nêu tên, phần tương đối vẫn gộp.
- ConsistencyStore: gộp mention tương đối vào thực thể cùng quan hệ nếu
  thuộc tính không mâu thuẫn (kiểu entity resolution theo thuộc tính);
  mâu thuẫn thì tách thực thể mới. Cứu được khi giá trị khác nhau, mù khi
  trùng giá trị tình cờ, và tách nhầm khi thực thể thật cập nhật giá trị.
  Truy vấn tương đối không có speaker thì mơ hồ: trả thực thể mới nhất.
- RecencyStore: mention đến không kèm speaker (metadata bị mất), đoán
  speaker là người vừa nói gần nhất về quan hệ đó; đoán sai thì misfile.
- ProvenanceStore: PhraseStore + nhật ký nguồn gốc từng fact; khi phát
  hiện gộp nhầm, tách lại theo speaker trong nhật ký khôi phục chính xác.
  Không có nhật ký thì fact đã gộp không tách lại được (thông tin mất).

Metric: false_merge (khóa chứa fact của >= 2 thực thể thật), misfile (fact
ghi vào khóa đã chứa thực thể khác), answer accuracy/swap khi hỏi từng
speaker về quan hệ của mình bằng cụm từ tương đối.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

RELATIONS = ("brother", "mother", "boss", "roommate")
ATTRIBUTES = ("city", "job", "age_band", "hobby")
VALUE_POOLS = {
    "city": ("Hue", "Da Lat", "Can Tho", "Hai Phong", "Vinh", "Quy Nhon",
             "Nha Trang", "Buon Ma Thuot"),
    "job": ("teacher", "doctor", "engineer", "farmer", "chef", "pilot",
            "lawyer", "artist"),
    "age_band": ("20s", "30s", "40s", "50s", "60s"),
    "hobby": ("chess", "fishing", "running", "painting", "music", "gardening"),
}


@dataclass(frozen=True)
class Mention:
    speaker: int
    relation: str
    attribute: str
    value: str
    named: bool = False

    @property
    def entity(self) -> tuple[int, str]:
        return (self.speaker, self.relation)

    @property
    def name(self) -> str:
        return f"{self.relation}#{self.speaker}"

    @property
    def phrase(self) -> str:
        return f"my {self.relation}"


@dataclass
class World:
    """Ground truth: (speaker, relation) -> {attribute: value}."""

    n_speakers: int
    relations: tuple[str, ...]
    facts: dict[tuple[int, str], dict[str, str]] = field(default_factory=dict)

    @classmethod
    def generate(cls, n_speakers: int, relations=RELATIONS,
                 attributes=ATTRIBUTES, pool_size: int | None = None,
                 seed: int = 0) -> "World":
        rng = random.Random(seed)
        facts = {}
        for s in range(n_speakers):
            for rel in relations:
                facts[(s, rel)] = {
                    attr: rng.choice(VALUE_POOLS[attr][:pool_size])
                    for attr in attributes
                }
        return cls(n_speakers, tuple(relations), facts)

    def mentions(self, named_fraction: float = 0.0, rounds: int = 1,
                 seed: int = 1, attributes=ATTRIBUTES) -> list[Mention]:
        """Mỗi vòng: mọi (speaker, relation, attribute) nói một lần, xáo trộn."""
        rng = random.Random(seed)
        out: list[Mention] = []
        for _ in range(rounds):
            batch = [
                Mention(s, rel, attr, self.facts[(s, rel)][attr],
                        named=rng.random() < named_fraction)
                for (s, rel) in sorted(self.facts)
                for attr in attributes
            ]
            rng.shuffle(batch)
            out.extend(batch)
        return out


class _BaseStore:
    """Khung chung: entities[key][attribute] = value; theo dõi nguồn gốc thật
    của từng khóa để đo false merge/misfile (chỉ để đo, store không dùng)."""

    def __init__(self) -> None:
        self.entities: dict[object, dict[str, str]] = {}
        self.key_entities: dict[object, set[tuple[int, str]]] = {}
        self.writes = 0
        self.misfiled = 0

    def _write(self, key: object, m: Mention) -> None:
        seen = self.key_entities.setdefault(key, set())
        if seen and m.entity not in seen:
            self.misfiled += 1
        seen.add(m.entity)
        self.entities.setdefault(key, {})[m.attribute] = m.value
        self.writes += 1

    def write(self, m: Mention) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def query(self, speaker: int, relation: str, attribute: str) -> str | None:
        raise NotImplementedError  # pragma: no cover

    @property
    def false_merge_keys(self) -> int:
        return sum(1 for v in self.key_entities.values() if len(v) > 1)

    @property
    def purity(self) -> float:
        """Tỉ lệ khóa chỉ chứa fact của đúng một thực thể thật."""
        if not self.key_entities:
            return 1.0
        return 1.0 - self.false_merge_keys / len(self.key_entities)

    @property
    def n_keys(self) -> int:
        return len(self.entities)


class PhraseStore(_BaseStore):
    """Khóa cụm từ bề mặt; nêu tên thì khóa tên (tên duy nhất nên an toàn)."""

    def write(self, m: Mention) -> None:
        self._write(m.name if m.named else m.phrase, m)

    def query(self, speaker: int, relation: str, attribute: str) -> str | None:
        return self.entities.get(f"my {relation}", {}).get(attribute)


class SpeakerStore(_BaseStore):
    """Khóa (speaker, relation): oracle, không bao giờ gộp nhầm."""

    def write(self, m: Mention) -> None:
        self._write(m.entity, m)

    def query(self, speaker: int, relation: str, attribute: str) -> str | None:
        return self.entities.get((speaker, relation), {}).get(attribute)


class NamedOnlyStore(_BaseStore):
    """Chỉ chuẩn hóa thực thể khi câu nói nêu tên; tương đối vẫn khóa cụm từ.

    Khác PhraseStore ở truy vấn: hỏi tương đối thì tra cụm từ, nhưng fact
    nêu tên nằm ở khóa tên nên truy vấn tương đối không thấy — nêu tên cứu
    ghi nhưng không cứu đọc nếu lúc hỏi lại nói "my brother".
    """

    def write(self, m: Mention) -> None:
        self._write(m.name if m.named else m.phrase, m)

    def query(self, speaker: int, relation: str, attribute: str,
              named: bool = False) -> str | None:
        key = f"{relation}#{speaker}" if named else f"my {relation}"
        return self.entities.get(key, {}).get(attribute)


class ConsistencyStore(_BaseStore):
    """Entity resolution theo nhất quán thuộc tính, không dùng speaker.

    Mention tương đối gộp vào thực thể cùng quan hệ mới nhất mà thuộc tính
    sắp ghi không mâu thuẫn (chưa có hoặc bằng); mâu thuẫn mọi ứng viên thì
    tạo thực thể mới. Mention nêu tên khóa theo tên. Truy vấn tương đối:
    thực thể cùng quan hệ mới nhất có thuộc tính đó (mơ hồ thì đoán mới nhất).
    """

    def __init__(self, require_match: bool = False) -> None:
        super().__init__()
        # require_match: chỉ gộp khi thuộc tính đã có và bằng (bằng chứng
        # dương); mặc định gộp cả khi chưa có thuộc tính (không mâu thuẫn).
        self.require_match = require_match
        self._order: list[tuple[str, object]] = []  # (relation, key) theo lần chạm
        self._counter = 0

    def write(self, m: Mention) -> None:
        if m.named:
            key: object = m.name
        else:
            key = self._resolve(m)
            if key is None:
                self._counter += 1
                key = f"{m.phrase}#{self._counter}"
        self._write(key, m)
        self._order.append((m.relation, key))

    def _resolve(self, m: Mention) -> object | None:
        for relation, key in reversed(self._order):
            if relation != m.relation:
                continue
            current = self.entities[key].get(m.attribute)
            if current == m.value or (current is None and not self.require_match):
                return key
        return None

    def query(self, speaker: int, relation: str, attribute: str) -> str | None:
        for rel, key in reversed(self._order):
            if rel == relation and attribute in self.entities[key]:
                return self.entities[key][attribute]
        return None

    def query_with_context(self, relation: str, attribute: str,
                           context_attribute: str,
                           context_value: str) -> str | None:
        """Hỏi kèm một thuộc tính đã biết của thực thể ("my brother, the
        teacher, lives where?"): lọc ứng viên khớp ngữ cảnh trước."""
        for rel, key in reversed(self._order):
            ent = self.entities[key]
            if (rel == relation and attribute in ent
                    and ent.get(context_attribute) == context_value):
                return ent[attribute]
        return None


class RecencyStore(_BaseStore):
    """Mention mất metadata speaker: đoán speaker vừa nói về quan hệ đó.

    Store khóa (speaker đoán, relation). Speaker thật chỉ dùng để đo lỗi.
    Lần đầu thấy quan hệ thì đoán speaker 0 (không có thông tin).
    """

    def __init__(self) -> None:
        super().__init__()
        self._last_speaker: dict[str, int] = {}

    def write(self, m: Mention, speaker_known: bool = False) -> None:
        if speaker_known:
            guessed = m.speaker
            self._last_speaker[m.relation] = m.speaker
        else:
            guessed = self._last_speaker.get(m.relation, 0)
        self._write((guessed, m.relation), m)

    def query(self, speaker: int, relation: str, attribute: str) -> str | None:
        return self.entities.get((speaker, relation), {}).get(attribute)


class ProvenanceStore(PhraseStore):
    """PhraseStore + nhật ký (key, speaker, attribute, value) từng fact.

    repair() tách mọi khóa đã gộp theo speaker trong nhật ký. Không có nhật
    ký (PhraseStore thường) thì sau khi ghi đè, giá trị cũ mất hẳn.
    """

    def __init__(self, keep_log: bool = True) -> None:
        super().__init__()
        self.keep_log = keep_log
        self.log: list[tuple[object, Mention]] = []

    def write(self, m: Mention) -> None:
        key = m.name if m.named else m.phrase
        if self.keep_log:
            self.log.append((key, m))
        self._write(key, m)

    def repair(self) -> dict[tuple[int, str], dict[str, str]]:
        """Khôi phục fact theo thực thể thật từ nhật ký (rỗng nếu không giữ)."""
        out: dict[tuple[int, str], dict[str, str]] = {}
        for _key, m in self.log:
            out.setdefault(m.entity, {})[m.attribute] = m.value
        return out


@dataclass
class EvalResult:
    accuracy: float        # hỏi tương đối đúng giá trị của chính speaker
    swap_rate: float       # trả giá trị của speaker khác (hoán đổi)
    missing_rate: float    # không có đáp án
    false_merge_keys: int
    n_keys: int
    misfile_rate: float


def evaluate(store: _BaseStore, world: World,
             attributes=ATTRIBUTES) -> EvalResult:
    """Hỏi mọi (speaker, relation, attribute) bằng cụm từ tương đối."""
    correct = swap = missing = total = 0
    for (s, rel), facts in sorted(world.facts.items()):
        for attr in attributes:
            if attr not in facts:
                continue
            total += 1
            answer = store.query(s, rel, attr)
            if answer is None:
                missing += 1
            elif answer == facts[attr]:
                correct += 1
            elif any(world.facts[(o, rel)].get(attr) == answer
                     for o in range(world.n_speakers) if o != s):
                swap += 1
    return EvalResult(
        accuracy=correct / total,
        swap_rate=swap / total,
        missing_rate=missing / total,
        false_merge_keys=store.false_merge_keys,
        n_keys=store.n_keys,
        misfile_rate=store.misfiled / store.writes if store.writes else 0.0,
    )


def run_store(store: _BaseStore, mentions: list[Mention]) -> _BaseStore:
    for m in mentions:
        store.write(m)
    return store


def nested_false_merge_probability(depth: int, n_speakers: int) -> float:
    """Xác suất ít nhất một mắt xích gộp nhầm trong chuỗi quan hệ lồng nhau.

    "my brother's wife's boss": mỗi mắt xích tương đối độc lập có xác suất
    1 - 1/n_speakers chạm thực thể của người khác khi khóa cụm từ (giả định
    speaker ngẫu nhiên đều ở mỗi mắt). depth=1 là "my brother".
    """
    if depth < 1 or n_speakers < 1:
        raise ValueError("depth and n_speakers must be >= 1")
    return 1.0 - (1.0 / n_speakers) ** depth


def coincidence_probability(pool_size: int, n_attributes: int) -> float:
    """Xác suất hai thực thể khác nhau trùng mọi thuộc tính đã quan sát
    (giá trị đều trên pool) — điều kiện để ConsistencyStore gộp nhầm im lặng."""
    if pool_size < 1 or n_attributes < 0:
        raise ValueError("pool_size >= 1, n_attributes >= 0")
    return (1.0 / pool_size) ** n_attributes
