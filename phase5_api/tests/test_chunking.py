from arasum.chunking import partition, plan_chunks, target_chunks
from arasum.text import to_units
from helpers import make_text


def test_target_chunks_values():
    assert target_chunks(600, 0.2, 18, 450) == 7
    assert target_chunks(3000, 0.1, 18, 450) == 17
    assert target_chunks(300, 0.1, 18, 450) == 2
    assert target_chunks(300, 0.3, 18, 450) == 5
    assert target_chunks(3000, 0.1, 100, 450) == 7      # capped by max_chunk_words


def test_more_ratio_more_chunks():
    ks = [target_chunks(1000, r, 18, 450) for r in (0.1, 0.2, 0.3)]
    assert ks == sorted(ks) and ks[0] < ks[-1]


def test_partition_covers_everything():
    counts = [5, 9, 12, 3, 7, 20, 4, 4, 11]
    for k in range(1, len(counts) + 3):
        parts = partition(counts, k)
        assert len(parts) == min(k, len(counts))
        assert parts[0][0] == 0 and parts[-1][1] == len(counts)
        assert all(a < b for a, b in parts)
        assert all(parts[i][1] == parts[i + 1][0] for i in range(len(parts) - 1))


def test_plan_chunks_invariants():
    units = to_units(make_text(1000), 80)
    for ratio in (0.1, 0.2, 0.3):
        chunks = plan_chunks(units, ratio, 18, 450)
        assert len(chunks) == target_chunks(1000, ratio, 18, 450)
        assert " ".join(c.text for c in chunks) == " ".join(units)
        assert sum(c.words for c in chunks) == 1000
        ws = [c.words for c in chunks]
        assert max(ws) - min(ws) <= 2 * max(len(u.split()) for u in units)
        assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_limited_by_units():
    chunks = plan_chunks(["a b c d e.", "f g h i j.", "k l m n o."], 0.3, 1, 450)
    assert len(chunks) == 3
