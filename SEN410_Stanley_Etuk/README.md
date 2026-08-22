# SEN 410 Lab Exercises - Stanley Etuk Version

This folder contains a separate version of the SEN 410 lab exercises for Stanley Etuk.

## Contents

- `diagrams/Exercise1_Stanley_LMS_Class_Diagram.drawio`
  - Alternative UML class model for a Library Management System.

- `diagrams/Exercise1_Stanley_LMS_Component_Diagram.drawio`
  - Alternative component diagram for Library Management System modules and service interfaces.

- `diagrams/Exercise4_Stanley_Ecommerce_Component_Diagram.drawio`
  - Alternative component diagram for a multi-tiered e-commerce architecture.

- `src/exercise2/stanley/products`
  - Java implementation of Singleton, Factory, and Abstract Factory patterns.

- `src/exercise3/stanley/notifications`
  - Java implementation of Adapter and Observer patterns.

## Opening the Diagrams

Open each `.drawio` file with draw.io:

1. Go to https://app.diagrams.net/
2. Select `File > Open From > Device`
3. Choose the required `.drawio` file from the `diagrams` folder
4. Export each diagram as PNG before PDF conversion

## Running Exercise 2

```powershell
javac -d out src\exercise2\stanley\products\*.java
java -cp out exercise2.stanley.products.Main
```

## Running Exercise 3

```powershell
javac -d out src\exercise3\stanley\notifications\*.java
java -cp out exercise3.stanley.notifications.Main
```
