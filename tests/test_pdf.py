import pytest

from mdanlp.pdf import convert_folder, pdf_to_text


def _make_pdf(path, text="Revenue increased"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4, 2))
    fig.text(0.1, 0.5, text)
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


def test_pdf_to_text_extracts_text(tmp_path):
    assert "Revenue increased" in pdf_to_text(_make_pdf(tmp_path / "a.pdf"))


def test_convert_folder_mirrors_subfolders_and_skips_bad_files(tmp_path):
    src = tmp_path / "pdfs"
    (src / "uk").mkdir(parents=True)
    _make_pdf(src / "uk" / "next.pdf")
    (src / "bad.pdf").write_bytes(b"not a pdf")
    with pytest.warns(UserWarning, match="bad.pdf"):
        written = convert_folder(src, tmp_path / "txt")
    assert [p.relative_to(tmp_path / "txt").as_posix() for p in written] == ["uk/next.txt"]
    assert "Revenue increased" in (tmp_path / "txt" / "uk" / "next.txt").read_text("utf-8")
