# Python Decken-Kamera Ray-Tracing Demo

Ein kompakter, halbwegs Echtzeit-fähiger CPU Ray Tracer in purem Python (numpy + pygame) mit statischer Decken-Kamera und einer leuchtenden Feuerkugel, die du per Mausklick abfeuern kannst.

## Funktionen
- Statische Decken-/Top-Down-Kamera in einem geschlossenen Raum
- Analytische Schnitt-Tests: Kugeln + sechs Raumebenen (keine externen Meshes)
- Klick: Feuerball abschießen (emissives Farb-Gradient + Punktlicht)
- Physikalisch angelehnte Bounces (3 Aufprälle, dann erlischt der Ball)
- Einfaches Licht: Ambient + gerichtetes „Sonnen“-Licht + dynamisches Punktlicht
- Laufzeit-skalierbare interne Auflösung (Performance <-> Qualität)
- Ein Tastendruck für 1280×720 Vollbild-Screenshot (`frame.png`)
- Reiner NumPy Pfad (Vorbereitung für optionale Numba-Beschleunigung)

## Schnellstart
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install numpy pygame numba  # numba optional
python main.py
```

Falls Numba installiert ist, kannst du problemlos später JIT-Versionen einzelner Funktionen hinzufügen (momentan reicht der Vektorpfad in NumPy meist aus).

## Kurze Funktionsweise
1. Primärstrahlen-Raster für aktuelle interne Auflösung erzeugen.
2. Strahlen einmalig nach Decken-Kamera-Rotation ausrichten (Cache bis Skalierung ändert).
3. Kugelschnitte (kleine Liste → Python-Schleife, intern vektorisiert) berechnen.
4. Raumebenen (6 Planes) schneiden.
5. Shading: Ambient + gerichtetes Licht + optionales Punktlicht durch aktiven Feuerball.
6. Emissive Farb-Gradient für Feuerball-Oberfläche (weiß-heiß → orange → dunkelrot).
7. Ergebnis hochskalieren (falls interne Auflösung < Fenster).

## Feuerball Mechanik
- Richtung: Aus Klickposition abgeleiteter Kamera-Strahl.
- Geschwindigkeit: Konstante Magnitude; elastische Reflektion an Raumgrenzen.
- Ende: Nach 3 Bounces deaktiviert (Licht verschwindet).
- Flicker: Leichte zufällige Helligkeitsschwankung pro Frame.

## Performance Tipps
- Standard-Skalierung (0.5) nutzen und schrittweise erhöhen.
- Bei FPS-Einbruch Skalierung reduzieren.
- Numba kann später Kugel- + Ebenen-Tests in einem Kernel bündeln.

## Mehr Objekte
Füge einfach weitere `Sphere` Instanzen zur `spheres` Liste in `main()` hinzu. Für sehr viele Objekte wäre ein Beschleunigungs-Daten­struktur (BVH, Grid) oder ein JIT-Kernel sinnvoll.