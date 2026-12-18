from mathula_tv import omnivoice_tts as ot


def test_a_clip_is_given_no_more_copies_than_the_project_can_run(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_COPIES_CAP", raising=False)
    assert [ot.copies_for(s) for s in (0, 15, 88, 400, 3000)] == [1, 1, 2, 2, 2]          # 4 were asked for and 2 ever answered, after the full 300 s of waiting, in every job
    monkeypatch.setenv("OMNIVOICE_COPIES_CAP", "4")                                        # the quota raised: the old plan returns
    assert [ot.copies_for(s) for s in (15, 30, 50, 88, 3000)] == [1, 2, 3, 4, 4]
    monkeypatch.setenv("OMNIVOICE_COPIES_CAP", "x")                                        # not a number: the default cap
    assert ot.copies_for(3000) == ot.COPIES_CAP
