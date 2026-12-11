"""final.tex / proposal_rev.tex → DOCX (pandoc). 그림은 PDF→PNG(300dpi), 표 주석은 표 아래 문단으로 옮김.
실행 (paper/에서): python make_docx.py  → final.docx, proposal_rev.docx   (pandoc, pdftoppm 필요)
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = HERE / "_docx_build"
(TMP / "figures").mkdir(parents=True, exist_ok=True)
for f in (HERE / "figures").glob("*.pdf"):
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(f), str(TMP / "figures" / f.stem)], check=True)


ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def resolve_refs(s):
    """pandoc가 처리하지 못하는 \\cite, \\ref, thebibliography를 PDF와 같은 번호의 텍스트로 바꾼다."""
    keys = re.findall(r"\\bibitem\{([^}]*)\}", s)
    num = {k: i + 1 for i, k in enumerate(keys)}
    s = re.sub(r"\\cite\{([^}]*)\}", lambda m: ", ".join(f"[{num[k.strip()]}]" for k in m.group(1).split(",")), s)
    labels = {}
    secs = 0
    for m in re.finditer(r"\\section\{[^}]*\}(\\label\{([^}]*)\})?", s):
        secs += 1
        if m.group(2):
            labels[m.group(2)] = ROMAN[secs]
    for env, fmt in [("figure", str), ("table", lambda i: ROMAN[i])]:
        n = 0
        for m in re.finditer(r"\\begin\{" + env + r"\*?\}(.*?)\\end\{" + env + r"\*?\}", s, re.S):
            n += 1
            lab = re.search(r"\\label\{([^}]*)\}", m.group(1))
            if lab:
                labels[lab.group(1)] = fmt(n)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels[m.group(1)], s)
    # 캡션에 번호 붙이기
    for env, word in [("figure", "Fig. "), ("table", "Table ")]:
        def cap(m, word=word):
            body = m.group(0)
            lab = re.search(r"\\label\{([^}]*)\}", body)
            if not lab:
                return body
            return body.replace("\\caption{", "\\caption{" + word + labels[lab.group(1)] + ". ", 1)
        s = re.sub(r"\\begin\{" + env + r"\*?\}.*?\\end\{" + env + r"\*?\}", cap, s, flags=re.S)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    # 참고문헌: 번호 붙은 문단으로
    i, j = s.index("\\begin{thebibliography}"), s.index("\\end{thebibliography}")
    items = re.split(r"\\bibitem\{[^}]*\}", s[i:j])[1:]
    refs = "\\section*{References}\n\n" + "\n\n".join(f"[{k + 1}] " + t.strip() for k, t in enumerate(items))
    s = s[:i] + refs + "\n" + s[j + len("\\end{thebibliography}"):]
    return re.sub(r"\$\^([a-z])\$", r"\\textsuperscript{\1}", s)


def prep_paper(s):
    s = resolve_refs(s)
    s = re.sub(r"\\includegraphics\[([^\]]*)\]\{\\figdir/([^}]*)\.pdf\}",
               lambda m: "\\includegraphics[width=" + ("6.5in" if "textwidth" in m.group(1) else "3.5in") + "]{"
               + str(TMP / "figures" / m.group(2)) + ".png}", s)
    s = s.replace("\\lvert", "|").replace("\\rvert", "|")
    s = s.replace("$|$bias$|\\le10\\%$", "|bias| ≤ 10%").replace("$|$", "|")
    s = s.replace("$S^*/S-1$", "S*/S − 1").replace("$S^*$", "S*")
    s = s.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
    s = re.sub(r"\\author\{\s*\\IEEEauthorblockN\{([^}]*)\}\s*\\IEEEauthorblockA\{([^}]*)\}\s*\}",
               r"\\author{\1, \2}", s)
    out, pending = [], []
    for ln in s.split("\n"):
        if ln.startswith("\\multicolumn{") and "\\scriptsize" in ln:
            note = ln[ln.index("\\scriptsize") + len("\\scriptsize"):].rstrip()
            pending.append(note[:-1].strip() if note.endswith("}") else note.strip())
            continue
        out.append(ln)
        if ln.strip() == "\\end{tabular}" and pending:
            out += [""] + ["\\emph{Note.} " + n for n in pending]
            pending = []
    s = "\n".join(out)

    def simp(m):
        spec = m.group(1).replace("@{}", "")
        spec = re.sub(r">\{[^}]*\\arraybackslash\}", "", spec)
        spec = re.sub(r"p\{[^}]*\}", "l", spec)
        return "\\begin{tabular}{" + spec + "}"
    s = re.sub(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})*)\}", simp, s)
    return s.replace("\\footnotesize", "")


for src, dst, prep in [("final.tex", "final.docx", prep_paper),
                       ("proposal_rev.tex", "proposal_rev.docx", lambda s: re.sub(r"\\vspace\{-?[0-9.]+em\}", "", s))]:
    t = TMP / src
    t.write_text(prep((HERE / src).read_text()))
    subprocess.run(["pandoc", str(t), "-f", "latex", "-t", "docx", "-o", str(HERE / dst)], check=True)
    print("wrote", dst)
