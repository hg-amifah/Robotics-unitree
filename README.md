# Projektbeskrivning

## Syfte

Syftet med projektet är att programmera en robot i en simuleringsmiljö med hjälp av NVIDIA Isaac Sim och Linux. Roboten ska kunna navigera från punkt A till punkt B och samtidigt förstå sin omgivning med hjälp av VLA (Vision-Language-Action). Målet är att roboten ska kunna tolka visuell information från miljön och använda den för att fatta beslut och utföra rätt handlingar.

**Projektmedlemmar:** Amir Fahdel, Villemo Kroon, Aidin Aljani, Max Delby och Lucas Silversten.

**Projektperiod:** 24 september 2026 – 27 november 2026.

## Så fungerar roboten

### 1. Simuleringsmiljö

Vi börjar med att skapa och konfigurera en simulerad miljö i NVIDIA Isaac Sim. Miljön ska innehålla en robot och olika objekt som roboten kan upptäcka och förhålla sig till under navigeringen.

### 2. Konfiguration av utvecklingsmiljön

Vi använder Linux som utvecklingsmiljö för att programmera roboten och konfigurera de verktyg som behövs. Isaac Sim används för att simulera robotens rörelser och testa dess funktioner.

### 3. Programmering av robotens rörelser

Vi programmerar roboten så att den kan röra sig från punkt A till punkt B i den simulerade miljön. Roboten ska kunna följa en planerad väg och utföra de rörelser som krävs för att nå målet.

### 4. Förståelse av omgivningen

Roboten ska kunna samla in och tolka visuell information från sin omgivning, exempelvis genom en kamera eller andra tillgängliga sensorer i simuleringen. Informationen ska hjälpa roboten att identifiera objekt och förstå hur miljön ser ut.

### 5. Implementering av VLA

Vi arbetar med VLA (Vision-Language-Action), en teknik som kopplar samman syn, språk och handlingar. Målet är att roboten ska kunna använda information från sin omgivning för att välja lämpliga handlingar och genomföra uppgifter i simuleringen.

### 6. Testning och förbättring

Vi testar robotens förmåga att navigera mellan två punkter och tolka sin omgivning. Om roboten stöter på problem analyserar vi orsaken och motverkar den genom förbätting av programmeringen, navigeringen eller hanteringen av visuell information.

### 7. Sluttest

När utvecklingen är klar testar vi hela systemet för att kontrollera att roboten kan genomföra den planerade uppgiften. Vi dokumenterar resultaten och sammanställer projektet före deadline den 27 november 2026.

# Tidsplan

| Period                | Arbetsuppgift                   | Mål                                                                             |
| --------------------- | ------------------------------- | ------------------------------------------------------------------------------- |
| 24–30 september       | Planering och förberedelser     | Bestämma projektets mål och undersöka Isaac Sim, Linux och VLA.                 |
| 1–20 oktober           | Installation och konfiguration  | Förbereda utvecklingsmiljön och kontrollera att simuleringen fungerar.          |
| 20 okt - 10 nov        | Skapa och konfigurera roboten   | Sätta upp roboten i simuleringsmiljön och testa grundläggande rörelser.         |
| 10 - 20 november         | Navigering från punkt A till B  | Programmera och testa robotens förmåga att nå en bestämd destination.           |
| 20 - 23 november         | Implementering av VLA           | Arbeta med robotens förmåga att tolka visuell information och välja handlingar. |
| 23 november | Förståelse av omgivningen       | Testa hur roboten upptäcker och tolkar objekt och andra delar av miljön.        |
| 26 november         | Testning och felsökning         | Testa hela systemet, hitta problem och förbättra robotens funktioner.           |
| 26  november        | Slutjustering och dokumentation | Slutföra tester, dokumentera resultat och förbereda presentationen.             |
| 27 november           | Deadline och slutredovisning    | Lämna in projektet och presentera resultatet.                                   |

# Riskanalys

| Risk                                                    | Konsekvens                                                     | Lösning                                                                                                      |
| ------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Problem med installationen av Isaac Sim eller Linux     | Utvecklingen försenas och roboten kan inte testas som planerat | Kontrollera systemkraven och testa installationen tidigt i projektet.                                        |
| Roboten kan inte navigera till punkt B                  | Roboten fastnar, tar fel väg eller når inte målet              | Testa navigeringen stegvis och justera robotens rörelseplanering och inställningar.                          |
| VLA-modellen tolkar omgivningen fel                     | Roboten väljer fel handling eller missförstår uppgiften        | Testa modellen i olika situationer och förbättra instruktioner och indata.                                   |
| Kameran eller sensorerna ger otillräcklig information   | Roboten har svårt att identifiera objekt eller förstå miljön   | Kontrollera sensorernas placering och inställningar samt förbättra förutsättningarna i simuleringen.         |
| Problem med kopplingen mellan VLA och robotens styrning | Roboten kan inte utföra de handlingar som modellen föreslår    | Testa kommunikationen mellan komponenterna separat innan hela systemet kopplas ihop.                         |
| Simuleringen blir långsam eller instabil                | Testningen tar längre tid eller avbryts                        | Anpassa simuleringens inställningar och minska onödig belastning på datorn.                                  |
| Tidsbrist före deadline                                 | Alla funktioner hinner inte bli klara                          | Prioritera grundläggande navigering först och lägg därefter till VLA och mer avancerad omgivningsförståelse. |
| Fel i robotens programkod                               | Roboten beter sig oväntat eller slutar fungera                 | Testa varje funktion separat, dokumentera ändringar och felsök stegvis.                                      |