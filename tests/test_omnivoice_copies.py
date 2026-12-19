from mathula_tv import omnivoice_tts as ot


def test_a_clip_is_given_no_more_copies_than_the_project_can_run(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_COPIES_CAP", raising=False)
    assert [ot.copies_for(s) for s in (0, 15, 88, 400, 3000)] == [1, 1, 2, 2, 2]          # 4 were asked for and 2 ever answered, after the full 300 s of waiting, in every job
    monkeypatch.setenv("OMNIVOICE_COPIES_CAP", "4")                                        # the quota raised: the old plan returns
    assert [ot.copies_for(s) for s in (15, 30, 50, 88, 3000)] == [1, 2, 3, 4, 4]
    monkeypatch.setenv("OMNIVOICE_COPIES_CAP", "x")                                        # not a number: the default cap
    assert ot.copies_for(3000) == ot.COPIES_CAP


def test_copies_are_split_over_the_services_and_a_request_goes_to_one_with_a_free_copy(monkeypatch):
    from mathula_tv import omnivoice_scale as sc

    assert sc.split(3, 1) == [3] and sc.split(1, 2) == [1, 0] and sc.split(3, 2) == [2, 1] and sc.split(9, 2) == [2, 2]
    monkeypatch.setenv("OMNIVOICE_EXTRA_SERVICES", "mathula-voice/europe-west1/omnivoice=https://voice-two.example/")
    monkeypatch.delenv("OMNIVOICE_COPIES_CAP", raising=False)
    assert sc.extra_urls() == ["https://voice-two.example"] and len(sc.targets()) == 2
    assert [ot.copies_for(s) for s in (15, 50, 88, 3000)] == [1, 3, 4, 4]          # the cap is two a service
    patched = []
    sc.set_min(3, call=lambda method, url, body=None, **kw: patched.append((url.split("/projects/")[1].split("/")[0], body["scaling"]["minInstanceCount"])) or {})
    assert patched == [("mathula-ai", 2), ("mathula-voice", 1)]
    client = ot.OmniVoiceClient("https://voice-one.example", extra_urls=["https://voice-two.example"])
    client.set_parallel(3)
    taken = [client._take_url() for _ in range(3)]
    assert sorted(u for u, _ in taken) == ["https://voice-one.example", "https://voice-one.example", "https://voice-two.example"]          # two copies in the first service, one in the second
    for _, give_back in taken:
        give_back()
