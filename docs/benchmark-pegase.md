# PEGASE benchmark: naša serijska vs naša OpenMP vs Eigen

**Datum:** 2026-12-14  
**Matrice:** PEGASE 2, PEGASE 6 i PEGASE 8 (`n = 18,482`)  
**Ukratko:** naša OpenMP verzija sa 8 niti je **2.2x brža od naše serijske verzije na PEGASE 6**, a brža je i na PEGASE 2 i PEGASE 8.

## Rezultati

Vremena su u milisekundama (medijana 7 mjerenja, niže je bolje).

| Matrica | Naš serijski | Naš OpenMP (8 niti) | Eigen SimplicialLLT | Ubrzanje OpenMP vs serijski |
|---|---:|---:|---:|---:|
| PEGASE 2 | 26.51 | 13.81 | 10.74 | **1.92x** |
| **PEGASE 6** | **15.51** | **6.96** | **5.11** | **2.23x** |
| PEGASE 8 | 61.46 | 35.05 | 34.65 | **1.75x** |

Mašinski čitljivi podaci su u [benchmark-pegase.csv](benchmark-pegase.csv).

![Ukupno vrijeme za PEGASE matrice](benchmark-pegase.svg)

## Šta je paralelizovano

- **AMD ordering:** paralelno se sortira i čisti početni graf susjedstva. Samo biranje i eliminacija čvorova su i dalje serijski.
- **Permutacija matrice:** kolone se sortiraju paralelno, a matrica se pravi u ravnim nizovima bez mnogo malih alokacija.
- **Numerička Cholesky faktorizacija:** kolone koje ne zavise jedna od druge rade se paralelno preko OpenMP taskova i elimination tree-a. Svaka nit ima svoj radni vektor.
- **Simbolička faktorizacija i trougaono rješavanje:** uglavnom ostaju serijski, ali su optimizovani (manje alokacija i brže sortiranje).

## Zašto je brže

1. **Manje trošenja vremena na pomoćne stvari.** AMD i permutacija sada koriste ravne nizove i ponovo koriste memoriju, pa nema hiljada malih alokacija.
2. **OpenMP zaista radi posao.** Permutacija i numerička faktorizacija se izvršavaju na više niti.
3. **Numerička faza ne plaća barijeru po svakoj koloni.** Taskovi se prave samo za dovoljno velike dijelove elimination tree-a, pa nema nepotrebnog OpenMP overhead-a.

Na PEGASE matricama najveći dio posla je AMD ordering, zato je najveća dobit od bržeg AMD-a, a paralelna numerička faza najviše pomaže na PEGASE 8.

## Ograničenja

- Mjereno na Apple M1 (8 jezgara), GCC 16.2.0, `-std=c++17 -O3 -fopenmp`, Eigen 3.4.0.
- Eigen `SimplicialLLT` je serijski. Eigen `PardisoLLT` nije mjeren jer MKL nije dostupan na ovoj mašini.
- Eigen je i dalje brži ukupno jer ima znatno brži AMD ordering (npr. na PEGASE 6: 2.55 ms vs 4.82 ms), dok je naša numerička faza na PEGASE 2 i PEGASE 8 čak brža od Eigenove.

## Reprodukcija

```bash
# OpenMP verzija
cd OpenMP_v1
make program_pegase_2 program_pegase_6 program_pegase_8
make bench-eigen EIGEN_INCLUDE=../third_party/eigen

# Naša OpenMP verzija (1 i 8 niti) + Eigen serijski
./build/bench-eigen --no-default --matrix-file matrices/pegase_6_complex.txt \
  --repeat 7 --threads 1,8 --only ours --no-pardiso --simple
./build/bench-eigen --no-default --matrix-file matrices/pegase_6_complex.txt \
  --repeat 7 --threads 1 --only eigen-simplicial --no-pardiso --simple

# Naša serijska verzija (root)
cd ..
make bench-eigen EIGEN_INCLUDE=third_party/eigen
./build/bench-eigen --no-default --matrix-file matrices/pegase_6_complex.txt \
  --repeat 7 --threads 1 --only ours --no-pardiso --simple
```
