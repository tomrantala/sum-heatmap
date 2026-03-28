# SUM Visual Attention Heatmap

Generate AI-predicted visual attention heatmaps for any website using the [SUM model](https://github.com/Arhosseini77/SUM) (Saliency Unification through Mamba).

URL in -> screenshot -> attention heatmap out.

## Suositus: Google Colab (CUDA)

Paikallinen Mac-ajo käyttää pure-Python korvausta mamba-ssm:lle, mikä tuottaa epätarkkoja tuloksia. **Google Colab + GPU antaa oikeat tulokset.**

### Käyttö

1. Avaa `sum_heatmap_colab.ipynb` Google Colabissa
2. `Runtime > Change runtime type > GPU (T4)`
3. Vaihda `URL = "https://meom.fi"` haluamaksesi
4. Aja kaikki solut
5. Viimeinen solu lataa tulokset koneellesi

Colab-notebook käyttää SUM:n omaa `from_pretrained()` + `predict_saliency_map()` API:a CUDA-kiihdytyksellä — ei monkey-patcheja.

## Paikallinen ajo (Mac, rajoitettu laatu)

### 1. Setup

```bash
cd ~/sum-heatmap
bash setup.sh
```

Asentaa venvin (`sum-env`), riippuvuudet ja Playwrightin.

### 2. Aja

```bash
source sum-env/bin/activate
python heatmap.py https://example.com
```

Tulokset `output/`-kansiossa:
- `example_com_screenshot.png` — screenshot
- `example_com_heatmap.png` — heatmap overlay

### Rajoitukset paikallisessa ajossa

- `mamba-ssm` ja `causal-conv1d` vaativat NVIDIA CUDA:n
- `heatmap.py` sisältää pure-Python selective_scan korvaajan (monkey-patch)
- Tulokset ovat karkeita — grouped scan yksinkertaistus pudottaa dataa
- MPS-kiihdytys toimii, mutta tuloksen laatu on huonompi kuin CUDA:lla

## Condition-asetukset

| Arvo | Tyyppi | Käytä |
|------|--------|-------|
| 0 | Luonnolliset kuvat (hiiri) | Valokuvat |
| 1 | Luonnolliset kuvat (eye-tracking) | Valokuvat |
| 2 | Verkkokauppa | Tuotesivut |
| 3 | UI / Web-sivut | Verkkosivut, sovellukset (oletus) |

Paikallisesti: muokkaa `CONDITION` arvoa `heatmap.py`:ssä.
Colabissa: muokkaa `CONDITION` arvoa solussa 3.

## Tiedostot

| Tiedosto | Kuvaus |
|----------|--------|
| `sum_heatmap_colab.ipynb` | Google Colab notebook (suositeltu) |
| `heatmap.py` | Paikallinen skripti (Mac, pure-Python mamba) |
| `setup.sh` | Paikallinen asennus |

## Linkit

- SUM repo: https://github.com/Arhosseini77/SUM
- HuggingFace malli: https://huggingface.co/safe-models/SUM
- Mallin painot (Google Drive): https://drive.google.com/file/d/14ma_hLe8DrVNuHCSKoOz41Q-rB1Hbg6A/view
