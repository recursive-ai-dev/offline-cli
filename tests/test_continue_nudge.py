from clichat.parsers import looks_unfinished


def test_unfinished():
    assert looks_unfinished("Found the file. Now I'll edit it")
    assert looks_unfinished("Let me check the tests:")
    assert looks_unfinished("Next I will run the build.")


def test_finished():
    assert not looks_unfinished("")
    assert not looks_unfinished("Done. I fixed the bug in foo.py and tests pass.")
    # A trailing colon alone must not trigger a nudge; only action lead-ins do.
    assert not looks_unfinished("Here are the results:")
    assert not looks_unfinished("The tests pass:")
