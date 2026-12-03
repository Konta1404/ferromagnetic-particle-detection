# Detekcija feromagnetnih čestica na mikroskopskim slikama

Rješenje OpenCV domaćeg zadatka: za svaku mikroskopsku sliku poprečnog presjeka
prstena pronalaze se pojedinačne čestice i za svaku se u CSV upisuje orijentisani
bounding box (centar, površina, duža/kraća strana, ugao).

Koristi se isključivo klasična obrada slike (OpenCV + NumPy + SciPy) — **bez
ikakvih modela mašinskog učenja**.

## Struktura

```
detect.py                 CLI: slike -> CSV fajlovi (+ opciono vizuelizacija)
grade.py                  skripta za ocjenjivanje (data uz zadatak)
particles/
    config.py             svi parametri algoritma na jednom mjestu (Params)
    segmentation.py       glavni tok: maska, pukotine, sjemena, rast regiona, spajanje
    morphology.py         morfološki alati (rekonstrukcija, h-maksimumi, susjedstvo regiona)
    refinement.py         popravka oblika regiona (rezanje, spajanje, dijeljenje)
    geometry.py           region -> orijentisani box (minAreaRect)
    io.py                 čitanje slika, pisanje CSV-a u traženom formatu
tests/test_pipeline.py    jedinični i end-to-end testovi (pytest)
predictions/              izlazni CSV fajlovi za date slike (V1..V6)
images/, gt/              ulazne slike i referentne anotacije (iz zadatka)
```

## Pokretanje

Potreban je Python 3.11 ili noviji. Isprobano na Windows 11 (Python 3.11) i
Ubuntu 24.04 (Python 3.12); za Python 3.15 `requirements.txt` sam bira novije
verzije NumPy/SciPy koje za njega postoje.

### 1. Instalacija zavisnosti

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ako PowerShell odbije da pokrene `Activate.ps1` ("running scripts is
disabled"), prvo dozvoli skripte za tu sesiju:
`Set-ExecutionPolicy -Scope Process Bypass`.

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Na Ubuntu/Debian-u, ako `python3 -m venv` javi da `ensurepip` nije dostupan,
prvo instaliraj paket `python3-venv` (`sudo apt install python3-venv`).

### 2. Detekcija

```bash
python detect.py images/ predictions/
```

Za svaku sliku `images/X.jpg` nastaje `predictions/X.csv`. Slike se obrađuju
paralelno (jedan proces po slici). Svaki proces zauzima ~550 MB RAM-a (svih 6
zajedno ~3.3 GB); na računaru sa manje memorije dodaj npr. `--workers 2`.

Dodatne opcije:

```bash
python detect.py images/ predictions/ --viz viz/     # sačuva i slike sa iscrtanim boxovima
python detect.py images/V3.jpg predictions/          # samo jedna slika
python detect.py images/ out/ --params '{"threshold_offset": 20}'   # promjena parametra (bash)
python detect.py --help
```

U Windows PowerShell-u navodnici unutar JSON-a moraju se escape-ovati:
`--params '{\"threshold_offset\": 20}'`.

### 3. Ocjena

```bash
python grade.py gt/ predictions/
```

### 4. Testovi

```bash
python -m pytest -q
```

## Rezultat

`python grade.py gt/ predictions/` nad datim slikama (CSV-ovi u `predictions/`
su upravo izlaz `detect.py` sa podrazumijevanim parametrima):

| slika | n_pred | n_gt | mean_f1 |
|-------|-------:|-----:|--------:|
| V1    |    800 |  737 |  0.7954 |
| V2    |    947 |  913 |  0.7830 |
| V3    |    524 |  463 |  0.5841 |
| V4    |    833 |  858 |  0.7418 |
| V5    |    429 |  399 |  0.5653 |
| V6    |    566 |  558 |  0.7560 |
| **prosjek** | | | **0.7043** |

Obrada svih 6 slika traje ~21 s (paralelno, računar sa 12 jezgara), ~7–20 s
po slici.

Napomene:

- V3 i V5 su najteže: tu se velike svijetle mase u referentnim anotacijama dijele
  po jedva vidljivim granicama zrna, koje se po boji/osvjetljaju gotovo ne
  razlikuju od samih čestica.
- Parametri su birani tako da maksimizuju `mean_f1` na ovih 6 slika. Susjedne
  vrijednosti većine parametara daju 0.69–0.70, ali neki su osjetljiviji
  (`crack_radius` ±1 → ~0.67, `blur_sigma` ±0.1 → ~0.68–0.69). Rezultat je,
  dakle, podešen na ove slike i na novim slikama realno je očekivati nešto niži.
- Bajt-identični CSV-ovi (i isti `mean_f1`) dobijeni su na Windows 11 i
  Ubuntu 24.04, sa verzijama iz `requirements.txt`, sa NumPy 2.5.5 + SciPy
  1.18.1 i sa OpenCV 4.14. Neke druge verzije biblioteka mogle bi zbog sitnih
  numeričkih razlika pomjeriti rezultat za nekoliko hiljaditih.

## Kako algoritam radi

1. **Slika "bakarnosti".** Slika se prebaci u Lab prostor i računa se
   `L* + w·(a* − 128)` — čestice su istovremeno svjetlije i crvenije od
   sivo-zelene izolacije, pa ova kombinacija razdvaja klase bolje od samog
   osvjetljaja. Slika se blago zamuti (Gauss) i normalizuje na 0–255 po
   percentilima, pa prag ne zavisi od ukupne osvijetljenosti snimka. Ako slika
   nema kontrasta (npr. prazna slika), ne prijavljuje se ništa.
2. **Maska čestica.** Otsu prag po slici (+ pomak), otvaranje uklanja sitne
   svijetle mrlje, a male tamne rupe unutar čestica se popunjavaju.
3. **Pukotine.** Morfološki *black-hat* filtar ističe tanke strukture tamnije od
   okoline — upravo uske pukotine između čestica koje se dodiruju. Oduzimanjem
   pukotina od maske i otvaranjem dobija se "jezgro" u kome su dodirujuće
   čestice razdvojene i na mjestima gdje pukotina nije potpuno tamna (uski vratovi
   se presijeku).
4. **Sjemena.** Sjemena su h-maksimumi distance transforma jezgra (centri
   "ispupčenja" koja su značajno deblja od veze sa susjedom); svaki dovoljno
   veliki komad jezgra bez svog maksimuma dobija dodatno sjeme. Svaka
   komponenta maske garantovano dobija bar jedno sjeme, pa nijedna čestica ne
   nestaje. Morfološka rekonstrukcija za h-maksimume radi se posebno za svaku
   komponentu (u njenom prozoru), što je ~10× brže od rekonstrukcije cijele
   slike, a daje identičan rezultat.
5. **Rast regiona (IFT watershed).** Sjemena se šire unutar maske pomoću
   `scipy.ndimage.watershed_ift`. Cijena koraka između dva susjedna piksela je
   *razlika* reljefa `−distanca − w·svjetlina`, pa se regioni susreću tamo gdje
   se reljef naglo mijenja — na tamnim pukotinama i oštrim prelazima svjetline.
   Pozadina ima maksimalnu cijenu i nema sjeme, tako da se labele ne "prelivaju"
   između odvojenih čestica.
6. **Spajanje.** Susjedni regioni koji se dodiruju dugom granicom (u odnosu na
   širinu manjeg) bez tamne pukotine se spajaju — to poništava prekomjerno
   cijepanje velikih zrna nepravilnog oblika.
7. **Popravka oblika.** Ručno označene čestice su kompaktne: popunjavaju ~70 %
   svog minimalnog pravougaonika ("fill ratio" = površina / površina
   `minAreaRect`). Tri koraka koriste tu mjeru, a svaka promjena se prihvata
   samo ako jasno poboljša fill ratio ponderisan površinom:
   - **rez između konkavnosti** — region koji slabo popunjava pravougaonik i ima
     dvije duboke, bliske konkavnosti (`cv2.convexityDefects`) presiječe se
     pravom linijom između njih (klasičan potpis dvije slijepljene čestice);
   - **spajanje u pravougaonik** — dva susjedna regiona bez tamne granice čija
     unija bolje popunjava zajednički pravougaonik od djelova se spajaju (npr.
     čestica presječena po dijagonali);
   - **dijeljenje po maksimumima** — region koji je i dalje loše pravougaon
     dijeli se po h-maksimumima svog distance transforma (h ∈ {3, 5, 8}); bira
     se podjela sa najboljim fill ratio-m.
8. **Boxovi.** Za svaki povezani region: `area_px` = broj piksela, a
   `cv2.minAreaRect` na blago zaglađenom regionu (Gauss σ = 1.5, prag 0.5) daje
   centar, stranice i ugao — tako pojedinačni piksel koji štrči ne povećava
   box. Ugao se svodi na pravac duže strane u opsegu [0, 180) (od +x ka +y, tj.
   u smjeru kazaljke na slici). Regioni manji od `min_area` piksela se ne
   prijavljuju (zanemarljiv uticaj na metriku ponderisanu površinom, a
   smanjuju šum).

Svi parametri su u [particles/config.py](particles/config.py), sa komentarom
šta rade. Podešeni su pretragom nad datim slikama, ocjenjujući rezultat
skriptom `grade.py`; sam algoritam ne koristi referentne anotacije.
