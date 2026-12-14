# Four-way CPU benchmark: our solver vs Eigen

**Datum:** 2026-12-14  
**Matrica:** kompleksni 2D Laplacian, `n = 40000`, `nnz(A) = 199200`  
**Zaključak u jednoj rečenici:** Eigen `PardisoLLT` je najbrži ukupno (1.99x brži od našeg serijskog solvera), Eigen `SimplicialLLT` je 1.35x brži, a naša OpenMP varijanta trenutno ne daje paralelno ubrzanje jer joj numerička faza nije paralelna.

## 1. Šta je mjereno

- **Our serial:** root `src/`, 1 thread, AMD ordering, serijski simplicijalni Cholesky.
- **Our OpenMP_v1:** `OpenMP_v1/` na HEAD-u, 6 threadova; OpenMP je aktivan u permutaciji, dok je numerička faktorizacija na HEAD-u serijska.
- **Eigen serial:** `Eigen::SimplicialLLT`, 1 thread, AMD ordering.
- **Eigen parallel:** `Eigen::PardisoLLT` + MKL, 6 threadova, Metis ordering, supernodalni Pardiso.

Sva mjerenja su rađena bez izmjene algoritma našeg solvera. Za OpenMP varijantu je korišten trenutni HEAD; zato tabela iskreno pokazuje i trenutno stanje te grane.

**Okruženje:** AMD Ryzen 5 3600 (6 jezgara / 12 threadova), WSL2 Ubuntu 24.04.5, GCC 13.3.0, Eigen 3.4.0, Intel MKL 2020.4, `-std=c++17 -O3 -DNDEBUG`. Za svaku konfiguraciju urađen je jedan warm-up i medijan 5 mjerenja; `grid200` je mjeren odvojeno, a ostale veličine u sweepu sa medijanom 3.

## 2. Glavna tabela

| Metrika | Our serial | Our OpenMP_v1 (6t) | Eigen SimplicialLLT | Eigen PardisoLLT (6t) |
|---|---:|---:|---:|---:|
| Threads | 1 | 6 | 1 | 6 |
| **Ukupno (ms)** | **220.342** | **222.740** | **162.795** | **110.475** |
| Ubrzanje vs naš serijski | 1.000x | 0.989x | 1.353x | 1.994x |
| Ordering / analysis (ms) | 41.429 | 44.278 | 7.539 | 79.825* |
| Symbolic (ms) | 14.721 | 17.953 | 5.806 | —* |
| Numeric (ms) | 152.821 | 150.552 | 141.333 | 17.204 |
| Triangular solve (ms) | 6.639 | 8.003 | 7.635 | 15.573 |
| `nnz(L)` | 1,059,680 | 1,059,680 | 1,139,835 | 1,073,803 |
| Fill (`nnz(L)/nnz(A)`) | 5.320 | 5.320 | 5.722 | 5.391 |
| Factor storage (MiB) | 16.169 | 16.169 | 17.392 | 16.385 |
| Peak RSS (MiB) | 81.5 | 88.4 | 59.4 | 78.1 |
| CPU utilization | 99% | 176% | 99% | 304% |
| Numeric rate (GFLOP/s) | 2.998 | 3.043 | 3.541 | 27.785 |
| Instructions (M, grid60) | 177.8 | n/a | 141.1 | 226.6 |
| D1 cache hit (grid60) | 96.9% | n/a | 96.1% | 98.3% |
| LLd cache hit (grid60) | 99.6% | n/a | 99.4% | 99.8% |
| Branch mispredict (grid60) | 3.5% | n/a | 3.9% | 6.1% |
| Relative residual | 8.74e-16 | 8.74e-16 | 9.18e-16 | 1.52e-16 |

\* Pardiso ne izlaže ordering i symbolic odvojeno; njegov `analysis` red (79.825 ms) sadrži oba.  
Zbir pojedinačnih fazi može se malo razlikovati od ukupnog vremena jer je svaka vrijednost medijan posebnih mjerenja.  
Cache redovi su iz **cachegrind** simulacije na `grid60` (`n = 3600`), jedan thread; nisu hardware counters. OpenMP cache statistika nije mjerena jer cachegrind nije pouzdan za višenitno izvršavanje. Peak RSS uključuje generisanje matrice i cijeli proces, ne samo faktor.  
Mašinski čitljiva verzija glavne tabele je u [benchmark-four-way.csv](benchmark-four-way.csv).

## 3. Chart

![Ukupno vrijeme po veličini 2D Laplaciana](benchmark-four-way.svg)

Chart koristi median 3 mjerenja za gridove 60–160 i finalni median 5 mjerenja za `grid200`; niže je bolje.

## 4. Šta brojevi znače

### 4.1 Serijsko poređenje

Eigen `SimplicialLLT` je **1.35x brži** od našeg serijskog solvera na `n = 40000`. Razlika nije dominantno u numeričkom kernelu:

- naš numeric: **152.821 ms**
- Eigen numeric: **141.333 ms** (1.08x brži)
- sa istim našim AMD poretkom Eigen numeric je **135.509 ms** (1.13x brži)

Glavni dio zaostatka je ordering i simbolička faza:

- ordering: **41.429 ms** kod nas vs **7.539 ms** kod Eigena (5.5x)
- symbolic: **14.721 ms** vs **5.806 ms** (2.5x)

Naš AMD proizvodi manji fill (`5.320` vs `5.722`), pa je numerički posao manji, ali je implementacija orderinga i dalje znatno skuplja. Triangular solve je kod nas čak nešto brži (6.639 ms vs 7.635 ms).

### 4.2 Paralelno poređenje

Naš `OpenMP_v1` na 6 threadova ima **222.740 ms**, praktično isto kao serijski (220.342 ms); u odnosu na sopstveni 1-thread rezultat (213.626 ms) je čak **0.96x**, tj. malo sporiji. Razlog je konkretan: na HEAD-u `OpenMP_v1/src/numeric.cpp` nema OpenMP pragme; paralelna je uglavnom permutacija, dok numerička faza — koja je 68% vremena — ostaje serijska. OpenMP_v1 na 1 threadu je 213.626 ms, tj. 1.03x brži od root serijskog zbog novijih optimizacija koda (`reserve`), ne zbog OpenMP-a; 6 threadova zatim dodaje overhead.

Za referencu, starija OpenMP numerička verzija iz commita `fa240df`, koja je zaista paralelizovala numeric, na `grid200` daje **229.198 ms na 1 thread** i **300.049 ms na 6 threadova** (0.76x). Dakle, stara paralelna numerička struktura je bila **sporija** od serijske, što se vidi i u `docs/prefetch.md`; trenutni HEAD je nema. Eigen Pardiso je jedini koji se u ovom poređenju stvarno skalira na 6 threadova: **149.412 ms na 1 thread** → **110.475 ms na 6 threadova** (1.35x).

### 4.3 Memorija

- Faktor je skoro iste veličine kod svih: **16.2–17.4 MiB**.
- Najmanji peak RSS ima Eigen serijski: **59.4 MiB**.
- Naš serijski: **81.5 MiB**, naša OpenMP varijanta: **88.4 MiB**.
- Pardiso: **78.1 MiB**, uz veći CPU utilization (304%) i najveći broj instrukcija.

Razlika u peak RSS-u je većim dijelom posljedica internih struktura i procesnog overheada, ne samog faktora; faktor je 16–17 MiB u svim slučajevima.

### 4.4 Cache i branch statistika

Cachegrind na `grid60` pokazuje da nijedna varijanta nema ozbiljan problem sa cache-om:

- D1 hit: **96.9%** (naš), **96.1%** (Eigen serial), **98.3%** (Pardiso)
- LLd hit: **99.6%**, **99.4%**, **99.8%**
- branch mispredict: **3.5%**, **3.9%**, **6.1%**

Pardiso ima najbolji D1 hit, ali i najviše instrukcija i branch mispredicta; njegova prednost dolazi od supernodalnog BLAS3 kernela, ne od cache-a. Naš solver ima više instrukcija od Eigen serijskog, ali manje od Pardisa.

Hardware brojači ciklusa/CPI nijesu dostupni u WSL2 okruženju, pa realni cycles/CPI nije moguće očitati; zato su prikazani GFLOP/s, CPU utilization, instrukcije, cache hit i branch statistika iz cachegrind simulacije.

## 5. Presuda

1. **Eigen PardisoLLT je najbrži ukupno:** 110.475 ms, **1.99x** brži od našeg serijskog solvera.
2. **Eigen SimplicialLLT je 1.35x brži** od našeg serijskog solvera; prednost je u orderingu i simboličkoj fazi, dok je numerički kernel blizu (1.08–1.13x).
3. **Naš OpenMP_v1 trenutno ne daje paralelno ubrzanje** jer numerička faza nije paralelna; 6 threadova je čak malo sporije od 1 threada.
4. **Stara paralelna numerička verzija je bila sporija**, pa nije rješenje samo „vratiti pragme“; potrebna je bolja paralelizacija numeričkog kernela.
5. **Memorija i cache nisu usko grlo:** faktor je 16–17 MiB, D1 hit je iznad 96%, LLd iznad 99%.

## 6. Ograničenja

- Mjerenja su sa **AMD Ryzen 5 3600, 6C/12T, WSL2 Ubuntu 24.04, GCC 13.3.0**. Apsolutna vremena su specifična za ovu mašinu.
- Korišten je median 5 mjerenja za `grid200`; run-to-run varijacija je oko 5–10%.
- Pardiso koristi **Metis ordering i supernodalni MKL kernel**, pa nije isti algoritam kao naš simplicijalni Cholesky. Poređenje je „biblioteka vs naša implementacija“, ne „isti kernel“.
- Cachegrind simulira cache i branch predikciju; to nije hardware PMU. Vrijednosti su korisne za relativno poređenje, ne kao apsolutni hardware brojači.
- Trenutni `OpenMP_v1` na HEAD-u ima serijski numeric. Legacy paralelni numeric je mjeren iz arhiviranog commita `fa240df` bez izmjene trenutnog koda.
- Rezultati su za kompleksni 2D Laplacian; slučajne HPD matrice mogu imati drugačiji fill i drugačiji odnos orderinga prema numeričkoj fazi.

## 7. Reprodukcija

```bash
# Eigen 3.4.0 i MKL
git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git third_party/eigen
sudo apt install intel-mkl

# Naš serijski solver + Eigen serijski/paralelni
make bench-eigen EIGEN_INCLUDE=third_party/eigen
MKL_THREADING_LAYER=GNU ./build/bench-eigen \
  --repeat 5 --grid 200 --no-default --threads 1,6 --detailed \
  --csv build/final-root-grid200.csv

# Naša OpenMP varijanta
cd OpenMP_v1
make bench-eigen EIGEN_INCLUDE=../third_party/eigen
MKL_THREADING_LAYER=GNU ./build/bench-eigen \
  --repeat 5 --grid 200 --no-default --threads 1,6 --no-pardiso --detailed \
  --csv ../build/final-omp-grid200.csv
```

Memorija je mjerena sa `/usr/bin/time -v`, a cache statistika sa:

```bash
valgrind --tool=cachegrind --cache-sim=yes --branch-sim=yes \
  ./build/bench-eigen --repeat 1 --grid 60 --no-default \
  --only ours --threads 1 --simple
```
