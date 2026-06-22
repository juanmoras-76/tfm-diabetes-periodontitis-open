# tfm-diabetes-periodontitis-open

Predicción de diabetes mellitus tipo 2 mediante aprendizaje automático, con análisis del valor añadido de variables de salud oral y periodontal. Trabajo Fin de Máster (Inteligencia Artificial).

El código de los pipelines, modelado, evaluación, calibración, interpretabilidad y la aplicación web de predicción está en [`src/`](src/) y [`scripts/`](scripts/).

## Fuentes de datos

El trabajo utiliza cuatro fuentes poblacionales: BRFSS 2023, ESdE 2023, SHARE Wave 8 y NHANES 2009--2014.

- **BRFSS, ESdE y NHANES** son microdatos de acceso público; los scripts de descarga/carga están incluidos, pero los ficheros en bruto no se versionan aquí (`data/raw/`, ignorado) por su tamaño. Pueden obtenerse libremente desde sus fuentes oficiales (CDC y Ministerio de Sanidad/INE).
- **SHARE** se distribuye bajo un End User Agreement que **prohíbe expresamente redistribuir sus microdatos**, en bruto o derivados, a terceros. Por ese motivo, este repositorio **no incluye ningún fichero de SHARE** (ni en `data/excel/`, ni datos procesados ni modelos derivados de esa fuente). Para reproducir esa parte del trabajo es necesario solicitar acceso propio en [share-eric.eu](http://www.share-project.org/) y colocar los ficheros descargados en `data/excel/share/`.

## Reproducibilidad

Los datasets procesados (`data/processed/`) y los artefactos de modelado se generan ejecutando los pipelines de `src/` sobre los datos en bruto; no se versionan por su tamaño. Cada módulo de `src/` incluye en su cabecera las instrucciones de ejecución.
