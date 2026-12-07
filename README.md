# Tasca avaluable CE_5073 3.1 — Classificació de pingüins de Palmer

* **Assignatura:** Programació d'Intel·ligència Artificial (CE_5073)
* **Unitat:** Unitat 3
* **Autor:** Miguel Ángel Juan Martínez
* **Repositori públic de GitHub:** https://github.com/majuan-iedib/tasca_ce_5073_3_1

---

## 1. Configuració de l'entorn i estructura del projecte

Per al desenvolupament de la pràctica s'ha configurat un entorn virtual aïllat mitjançant **Conda** (`ce5073_31`) amb Python 3.11 i les biblioteques requerides (`pandas`, `numpy`, `scikit-learn`, `seaborn`, `flask` i `requests`).

L'estructura del projecte s'ha organitzat de manera modular separant la configuració comuna, l'entrenament, el servidor web i el client de proves:

* `config/cfg.py`: definició de l'enumeració `Species` (`IntEnum`) per codificar la variable objectiu, així com les constants amb les columnes categòriques (`island`, `sex`), numèriques (`bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`) i els noms dels models.
* `train.py`: càrrega del dataset `penguins` des de `seaborn`, eliminació de registres amb valors `NA`, divisió estratificada (80% entrenament / 20% prova amb `random_state=1`), escalat estàndard ($\mu=0, \sigma=1$) sobre les variables numèriques ajustat únicament amb el conjunt d'entrenament, codificació *one-hot* mitjançant `DictVectorizer`, entrenament dels 4 models i serialització amb `pickle`.
* `models/`: directori amb els 4 fitxers binaris serialitzats (`lr_model.pck`, `svm_model.pck`, `dt_model.pck`, `knn_model.pck`), cada un contenint la tupla `(StandardScaler, DictVectorizer, model)`.
* `app.py`: servidor web desplegat amb **Flask** que exposa l'endpoint dinàmic `/predict/<model_name>` per atendre peticions `POST` en format JSON per a cadascun dels quatre models (`lr`, `svm`, `dt`, `knn`).
* `client.py`: script client que envia dues peticions de prova per a cadascun dels quatre models i mostra les respostes JSON formatejades.
* `environment.yml`: exportació de l'entorn virtual de Conda per garantir la reproductibilitat del projecte.

### Estructura del projecte a Visual Studio Code

> ![Panell Explorer de Visual Studio Code amb totes les carpetes (`config`, `models`) i fitxers (`app.py`, `client.py`, `train.py`, `environment.yml`) desplegats](assets/img/1_directoris.png "Panell Explorer de Visual Studio Code amb totes les carpetes (`config`, `models`) i fitxers (`app.py`, `client.py`, `train.py`, `environment.yml`) desplegats")

### Configuració de l'entorn (`environment.yml`)

L'arxiu `environment.yml` s'ha generat executant `conda env export > environment.yml` amb l'entorn `ce5073_31` actiu:

> ![Contingut del fitxer `environment.yml` obert a Visual Studio Code on s'apreciï el nom de l'entorn i les dependències instal·lades](assets/img/2_environment.png "Contingut del fitxer `environment.yml` obert a Visual Studio Code on s'apreciï el nom de l'entorn i les dependències instal·lades")

---

## 2. Resum dels models entrenats

Els quatre algorismes de classificació s'han entrenat sobre el 80% de les dades netes (266 registres) i s'han avaluat sobre el 20% restant (67 registres):

| Identificador | Algorisme | Hiperparàmetres principals | Fitxer serialitzat | Precisió en test |
| :--- | :--- | :--- | :--- | :---: |
| `lr` | Regressió Logística | `C=100.0, solver='lbfgs', max_iter=1000, random_state=1` | `models/lr_model.pck` | 98.51% |
| `svm` | Support Vector Machine | `kernel='rbf', C=1.0, gamma=0.2, probability=True, random_state=1` | `models/svm_model.pck` | 100% |
| `dt` | Arbre de Decisió | `criterion='gini', max_depth=4, random_state=1` | `models/dt_model.pck` | 100% |
| `knn` | K-Nearest Neighbours | `n_neighbors=5, p=2, metric='minkowski'` | `models/knn_model.pck` | 100% |

> ![Output de l'execució del train.py](assets/img/7_train.png "Output de l'execució del train.py")

---

## 3. Execució del client i anàlisi de les prediccions

Per validar el desplegament del servei web en Flask (`http://127.0.0.1:8000`), s'ha executat `client.py` enviant dos exemplars de pingüí diferents a cada un dels quatre endpoints:

* **Exemplar 1 (Petició 1):** pingüí mascle de l'illa *Torgersen*, amb bec curt i alt (`bill_length_mm: 39.1`, `bill_depth_mm: 18.7`), aleta curta (`181.0 mm`) i massa corporal lleugera (`3750.0 g`). Morfològicament i geogràficament correspon a l'espècie **Adelie** (`species_id: 0`).
* **Exemplar 2 (Petició 2):** pingüí femella de l'illa *Biscoe*, amb bec allargat i estret (`bill_length_mm: 46.1`, `bill_depth_mm: 13.2`), aleta llarga (`211.0 mm`) i massa corporal elevada (`4500.0 g`). Morfològicament i geogràficament correspon a l'espècie **Gentoo** (`species_id: 2`).

---

### 3.1. Model 1: Regressió Logística (`/predict/lr`)

> ![Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/lr` i les seves respostes HTTP 200](assets/img/6_clients_lr.png "Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/lr` i les seves respostes HTTP 200")

**Comentari del resultat:**
El model de regressió logística classifica correctament el primer exemplar com a **Adelie** (`species_id: 0`) amb una probabilitat del **100%** (`1.0`), i el segon exemplar com a **Gentoo** (`species_id: 2`) amb una probabilitat del **99.98%** (`0.9998`). La separació lineal en l'espai estandarditzat mostra una confiança pràcticament absoluta per a ambdós casos.

---

### 3.2. Model 2: Support Vector Machine (`/predict/svm`)

> ![Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/svm` i les seves respostes HTTP 200](assets/img/5_clients_svm.png "Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/svm` i les seves respostes HTTP 200")

**Comentari del resultat:**
La màquina de vectors de suport amb nucli gaussià (`rbf`) coincideix en ambdues prediccions: classifica el primer pingüí com a **Adelie** (`species_id: 0`) amb una confiança del **99.49%** (`0.9949`) i el segon com a **Gentoo** (`species_id: 2`) amb una confiança del **98.72%** (`0.9872`). Tot i que les probabilitats estimades per calibratge són lleugerament més conservadores que en la regressió logística, el marge de decisió continua essent molt clar.

---

### 3.3. Model 3: Arbre de Decisió (`/predict/dt`)

> ![Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/dt` i les seves respostes HTTP 200](assets/img/4_clients_dt.png "Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/dt` i les seves respostes HTTP 200")

**Comentari del resultat:**
L'arbre de decisió (`max_depth=4`) classifica el primer exemplar com a **Adelie** (`species_id: 0`) i el segon com a **Gentoo** (`species_id: 2`), amb una probabilitat de **1.0** (`100%`) en ambdós casos. Això indica que les fulles finals de l'arbre assolides per aquestes dues combinacions de característiques són completament pures dins el conjunt d'entrenament.

---

### 3.4. Model 4: K-Nearest Neighbours (`/predict/knn`)

> ![Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/knn` i les seves respostes HTTP 200](assets/img/3_clients_knn.png "Execució de `client.py` mostrant la Petició 1 i Petició 2 sobre `/predict/knn` i les seves respostes HTTP 200")

**Comentari del resultat:**
L'algorisme KNN (`n_neighbors=5`) assigna la classe **Adelie** (`species_id: 0`) a la primera petició i **Gentoo** (`species_id: 2`) a la segona, amb una probabilitat del **100%** (`1.0`) en totes dues. Això significa que els 5 veïns més propers (segons la distància euclidiana sobre les variables normalitzades i codificades) pertanyen unànimement a l'espècie predita en cada cas.
