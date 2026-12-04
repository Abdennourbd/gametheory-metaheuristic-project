"""Vérifications statiques du rapport LaTeX (sans compilateur TeX).

Contrôle :
  - l'équilibre des environnements \\begin{...} / \\end{...} ;
  - l'équilibre des accolades (hors \\{ \\}) ;
  - l'existence des fichiers \\input{...} et \\includegraphics{...} ;
  - la cohérence des \\label / \\ref / \\eqref ;
  - la cohérence des \\cite et des \\bibitem.
Sort avec le code 1 si une erreur est détectée.
"""
import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(BASE, "main.tex")


def strip_comments(text):
    out = []
    for line in text.splitlines():
        # un % non échappé commence un commentaire
        idx = None
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                idx = i
                break
            i += 1
        out.append(line if idx is None else line[:idx])
    return "\n".join(out)


def main():
    with open(TEX, encoding="utf-8") as f:
        raw = f.read()
    text = strip_comments(raw)
    errors = []

    # 1) environnements
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.group(1), m.group(2).strip()
        line = text[:m.start()].count("\n") + 1
        if kind == "begin":
            stack.append((env, line))
        else:
            if not stack:
                errors.append(f"ligne {line} : \\end{{{env}}} sans \\begin")
            elif stack[-1][0] != env:
                errors.append(
                    f"ligne {line} : \\end{{{env}}} alors que "
                    f"\\begin{{{stack[-1][0]}}} (ligne {stack[-1][1]}) est ouvert"
                )
                stack.pop()
            else:
                stack.pop()
    for env, line in stack:
        errors.append(f"ligne {line} : \\begin{{{env}}} non fermé")

    # 2) accolades (hors \{ et \})
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                line = text[:i].count("\n") + 1
                errors.append(f"ligne {line} : accolade fermante en trop")
                depth = 0
        i += 1
    if depth != 0:
        errors.append(f"accolades non équilibrées (reste {depth})")

    # 3) fichiers inclus
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        path = m.group(1).strip()
        full = path if path.endswith(".tex") else path + ".tex"
        if not os.path.exists(os.path.join(BASE, full)):
            errors.append(f"\\input introuvable : {full}")

    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        path = m.group(1).strip()
        if not os.path.exists(os.path.join(BASE, path)):
            errors.append(f"\\includegraphics introuvable : {path}")

    # 4) labels / refs (les labels peuvent être définis dans les fichiers inclus)
    included_text = []
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        path = m.group(1).strip()
        full = path if path.endswith(".tex") else path + ".tex"
        full_path = os.path.join(BASE, full)
        if os.path.exists(full_path):
            with open(full_path, encoding="utf-8") as f:
                included_text.append(strip_comments(f.read()))
    labels_text = text + "\n" + "\n".join(included_text)
    labels = set(re.findall(r"\\label\{([^}]+)\}", labels_text))
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", text))
    for r in sorted(refs - labels):
        errors.append(f"\\ref sans \\label : {r}")

    # 5) citations
    cites = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", text):
        cites.update(x.strip() for x in m.group(1).split(","))
    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    for c in sorted(cites - bibs):
        errors.append(f"\\cite sans \\bibitem : {c}")

    if errors:
        print("ERREURS DÉTECTÉES :")
        for e in errors:
            print(" -", e)
        return 1

    print(f"Rapport valide : {len(labels)} labels, {len(refs)} références, "
          f"{len(bibs)} bibliographies, environnements et accolades équilibrés.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
