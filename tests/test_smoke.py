def test_version_and_paths():
    import mdanlp
    from mdanlp.paths import DATA_DIR, REPO_ROOT

    assert mdanlp.__version__ == "2.0.0"
    assert DATA_DIR.name == "data"
    assert DATA_DIR.parent == REPO_ROOT
