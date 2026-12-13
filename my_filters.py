# my_filters.py

def web_quality(document, record):
    # FineWeb : garder les pages clairement en anglais et assez longues
    return record["language_score"] >= 0.9 and record["token_count"] >= 200

def clean_code(document, record):
    # CodeParrot : garder les fichiers de taille raisonnable, sans lignes géantes
    # (souvent des données ou du code généré), et qui définissent des fonctions
    lines = document.splitlines()
    if not (20 <= len(lines) <= 1000):
        return False
    return max(len(l) for l in lines) <= 200 and "def " in document