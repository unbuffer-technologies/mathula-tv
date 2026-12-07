from mathula_tv.context_providers import NoContextProvider, PoliticsContextProvider, providers_for


def cls(domain, secondary=[]): return {"primary_domain": domain, "secondary_domains": secondary}


def test_missing_context_warns(tmp_path):
    result = PoliticsContextProvider(tmp_path / "missing").enrich(cls("politics"), "election")
    assert not result["enrichment_applied"] and result["warnings"]


def test_politics_excluded_from_unrelated(tmp_path):
    path = tmp_path / "politics.json"
    path.write_text('{"verified_facts":[{"fact":"election results"}]}')
    result = PoliticsContextProvider(path).enrich(cls("general_news"), "weather")
    assert not result["enrichment_applied"] and result["source_checksum"] is None


def test_providers_follow_the_domain(tmp_path):
    politics = tmp_path / "politics.json"
    politics.write_text('{"verified_facts":[]}')
    assert isinstance(providers_for(cls("politics"), politics)[0], PoliticsContextProvider)
    assert isinstance(providers_for(cls("mixed", ["politics"]), politics)[0], PoliticsContextProvider)
    assert isinstance(providers_for(cls("general_news"), politics)[0], NoContextProvider)
