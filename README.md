# 🔍 Smartes Fundbüro mit Computer Vision

Ein Prototyp für ein digitales Fundbüro auf Basis von **Streamlit** und **TensorFlow / Keras**. Die Anwendung nutzt Bildverarbeitung zur automatischen Sortierung und Zuordnung von Fundstücken zu Lagerplätzen.

## ⚙️ Funktionsweise & Modell-Repurposing

Die Anwendung verwendet eine **MobileNetV2-Architektur** (`keras_model.h5`), die mit einem Binär-Klassifikator trainiert wurde (`units=2` in der Softmax-Ausgabeschicht). 

Um dieses Modell im Kontext der Mechatronik und Logistik zu nutzen, werden die ursprünglichen binären Klassen im Code wie folgt umgemappt:

* **Klasse 0** $\rightarrow$ **Oberbekleidung** (Jacken, Pullover) $\rightarrow$ *Lagerung: Kiste A (Schrank)*
* **Klasse 1** $\rightarrow$ **Accessoires** (Mützen, Taschen, Schals) $\rightarrow$ *Lagerung: Kiste B (Regal)*

## 🚀 Installation & Lokaler Start

### 1. Repository klonen
```bash
git clone [https://github.com/DEIN_USERNAME/fundbuero-app.git](https://github.com/DEIN_USERNAME/fundbuero-app.git)
cd fundbuero-app