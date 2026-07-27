# PRE-00: syntetyczny pretest stanu komponentu i pola rewizji

## 1. Status i cel dokumentu

Ten dokument jest kanonicznym kontraktem eksperymentalnym PRE-00 w granicy projektu `experiments-lab`. Zamraża definicje danych, stanów, zdarzeń, trybów modelu i kryteriów poprawności przed implementacją generatora, oracle, replayu, metryk oraz modeli.

Wszystkie późniejsze zadania implementacyjne PRE-00 muszą być zgodne z tym dokumentem. Zmiana któregokolwiek elementu zamrożonego kontraktu wymaga jawnej decyzji eksperymentalnej, zapisanej przed zmianą implementacji i wyników.

## 2. Cel pretestu

PRE-00 sprawdza, czy posteriorowy stan węzłów komponentu oraz jego retrospektywne rewizje są identyfikowalne w przyjętym procesie generatywnym i odzyskiwalne z danych dostępnych modelowi. Pretest oddziela problem stanu komponentu od jakości encodera językowego: atom jest syntetyczną obserwacją wektorową, a nie tekstem.

PRE-00 nie formułuje claimów socjologicznych. Stan referencyjny oznacza dokładny posterior procesu syntetycznego, nie prawdziwy stan społeczny ani prawdę o dyskusji.

## 3. Zakres włączony

PRE-00 obejmuje:

- syntetyczne obserwacje wektorowe;
- skierowany, w podstawowym preteście acykliczny graf relacji parent–child;
- append-only ingest, rozumiany jako monotoniczne ujawnianie informacji;
- placeholdery parentów znanych z identyfikatora i relacji, lecz jeszcze niepobranych;
- replay zdarzeń poza kolejnością emisji i relacji;
- oracle wyznaczający dokładny posterior;
- pełny model snapshotowy;
- model przyrostowy;
- pełne, atomowe pole rewizji na małych grafach.

## 4. Zakres wyłączony

PRE-00 nie obejmuje:

- tekstu ani modeli embeddingowych;
- BERT, LLM ani ich hidden layers;
- obrazów, audio ani wideo;
- danych produkcyjnych ani innych danych rzeczywistych;
- etykiet semantycznych takich jak stance, topic, frame lub actor;
- splitu ani merge'u dyskusji;
- wpływu społecznego ani wnioskowania przyczynowego;
- optymalizacji produkcyjnej;
- rzadkich ani patchowych pól rewizji;
- predykcji przyszłej dynamiki jako celu podstawowego.

## 5. Porządki czasu i relacji

Dla węzła \(v\) rozróżnia się trzy niezależne informacje:

- `emit_time(v)` — czas utworzenia atomu przez proces generatywny;
- `ingest_time(v)` — czas lub krok, w którym obserwacja atomu została przyjęta przez replay;
- `parent(v) -> v` — skierowaną relację strukturalną od parenta do childa.

Żadnego z tych porządków nie wolno automatycznie wyprowadzać z pozostałych. Relacja parent–child nie ustala kolejności ingestu, ingest nie musi zachowywać czasu emisji, a czas emisji nie zastępuje relacji grafowej.

Przykład child-before-parent: atom `c` ma parenta `p`, czyli `p -> c`. Zdarzenie dla `c` może nadejść w kroku \(t=1\), ujawniając obserwację \(y_c\), identyfikator `p` i krawędź `p -> c`. Snapshot tworzy wtedy materializowany `c` oraz placeholder `p`. Obserwacja \(y_p\) może nadejść dopiero w kroku \(t=4\), zastępując placeholder `p` węzłem materializowanym bez zmiany jego `node_id` i bez tworzenia drugiego węzła.

## 6. Obiekty domenowe

- `MaterializedNode` — węzeł o stabilnym `node_id`, dla którego obserwacja \(y_i\) jest dostępna. Zawiera pola model-visible: `node_id`, obserwację i ujawnione metadane relacyjne oraz czasowe.
- `PlaceholderNode` — węzeł o stabilnym `node_id`, znany z ujawnionej relacji, ale bez dostępnej obserwacji. Nie może zawierać \(y_i\) ani informacji ujawnionej później.
- `ObservedEdge` — ujawniona skierowana krawędź `(parent_id, child_id)`. Jej końce są identyfikowane przez stabilne `node_id`.
- `IngestEvent` — atomowe, idempotentne ujawnienie jednej logicznej porcji informacji w kroku replayu. Zawiera identyfikatory, payload dostępny modelowi i techniczny identyfikator zdarzenia.
- `ObservedSnapshot` — całość informacji ujawnionej do danego kroku, zdefiniowana formalnie w sekcji 8.
- `OracleState` — dokładny posterior stanów latentnych wyznaczony z bieżącego snapshotu i znanych parametrów generatora.
- `FullModelState` — estymata stanu oracle wyznaczona przez pełny model z całego bieżącego snapshotu.
- `IncrementalModelState` — estymata stanu oracle oraz ewentualna pamięć aktualizowane z poprzedniego stanu, bieżącego zdarzenia i ograniczonego kontekstu.
- `RevisionField` — mapa indeksowana stabilnym `node_id`, opisująca zmianę posteriorowego lub estymowanego stanu wcześniejszych atomów.

Pola model-visible obejmują wyłącznie zawartość \(O_t\), bieżącego zdarzenia \(\omega_t\) oraz — w trybie przyrostowym — dozwolonego kontekstu \(K_t^B\). Parametry procesu generatywnego i latentne \(z_i\) są dostępne generatorowi; oracle zna parametry generatora, lecz oblicza posterior wyłącznie na podstawie \(O_t\), bez użycia zrealizowanych \(z_i\) jako obserwacji. Pola techniczne, takie jak `event_id`, numer kroku replayu, seed eksperymentu i identyfikator przebiegu, służą do audytu, deduplikacji i ewaluacji; nie mogą niejawnie przenosić informacji oracle-only ani przyszłej.

**Widoczność danych**

| pole | generator | oracle | full model | incremental model | ewaluacja |
|---|---:|---:|---:|---:|---:|
| stabilne `node_id` i ujawnione identyfikatory relacji | tak | tak | tak, w \(O_t\) | tak, w \(\omega_t\) lub \(K_t^B\) | tak |
| obserwacje \(y_i\) ujawnione do kroku \(t\) | tak | tak | tak, w \(O_t\) | tylko bieżące lub pobrane w budżecie \(B\) | tak |
| placeholder i ujawnione krawędzie | tak | tak | tak, w \(O_t\) | tylko bieżące lub pobrane w budżecie \(B\) | tak |
| `emit_time` i `ingest_time` ujawnione w \(T_t\) | tak | tak | tak | tylko bieżące lub pobrane w budżecie \(B\) | tak |
| znane parametry generatora | tak | tak | nie | nie | tak, do konfiguracji i audytu |
| zrealizowany latent \(z_i\) | tak | nie jako wejście posterioru | nie | nie | tak, tylko do diagnostyki generatora |
| przyszły graf, przyszłe obserwacje i przyszłe zdarzenia | tak | nie | nie | nie | tylko po zakończeniu przebiegu |
| `branch_id`, jeśli istnieje | tak | nie | nie | nie | tak, wyłącznie do audytu lub podziału danych |
| posterior \(S_t^\star\) | wyliczany poza generatorem | tak, jako wynik | nie jako wejście | nie jako wejście | tak, jako cel referencyjny |
| `event_id`, seed i identyfikator przebiegu | tak | tylko do audytu/deduplikacji | nie jako cecha | tylko `event_id` do deduplikacji | tak |

## 7. Semantyka zdarzenia ingestu

Pojedyncze zdarzenie ingestu może wykonać jedną atomową zmianę semantyczną:

- utworzyć nowy atom materializowany;
- utworzyć placeholder znanego, ale niepobranego parenta;
- zastąpić placeholder atomem materializowanym przy zachowaniu `node_id`;
- ujawnić nową krawędź;
- ujawnić obserwację istniejącego węzła.

Zastąpienie placeholdera jest monotonicznym uszczegółowieniem informacji: węzeł przechodzi z \(V_t^{ph}\) do \(V_t^{mat}\), ale jego tożsamość i wcześniej ujawnione relacje pozostają niezmienione. Zdarzenie ponownie ujawniające identyczną, już uwzględnioną informację jest no-op. Sprzeczna obserwacja dla tego samego węzła nie jest poprawnym zdarzeniem PRE-00.

Batch ingestu jest uporządkowaną listą zdarzeń atomowych stosowanych kolejno. Nie stanowi nowego typu semantycznego ani pojedynczego niepodzielnego kroku posterioru.

## 8. Snapshot obserwowany

Po kroku ingestu \(t\) snapshot ma postać:

\[
O_t = (V_t^{mat}, V_t^{ph}, E_t^{obs}, Y_t, T_t),
\]

gdzie:

- \(V_t^{mat}\) to atomy z dostępną obserwacją;
- \(V_t^{ph}\) to placeholdery;
- \(E_t^{obs}\) to krawędzie poznane do kroku \(t\);
- \(Y_t\) to obserwacje dostępne do kroku \(t\), przypisane do `node_id`;
- \(T_t\) to techniczne dane czasu emisji i ingestu ujawnione do kroku \(t\).

Zbiory \(V_t^{mat}\) i \(V_t^{ph}\) są rozłączne. Każdy koniec krawędzi z \(E_t^{obs}\) należy do ich sumy. Snapshot nie może zawierać informacji poznanych po kroku \(t\), w szczególności przyszłych obserwacji, krawędzi, zdarzeń ani latentów. Kolejność przechowywania elementów nie jest częścią semantyki \(O_t\).

## 9. Stan oracle

Stan oracle dla snapshotu \(O_t\) jest dokładnym posteriorem:

\[
S_t^\star =
\left\{
(\mu_{i,t}^\star,\Sigma_{i,t}^\star)
\right\}_{i\in V_t^{mat}\cup V_t^{ph}},
\]

gdzie:

\[
\mu_{i,t}^\star =
\mathbb E[z_i\mid O_t]
\]

oraz:

\[
\Sigma_{i,t}^\star =
\operatorname{Var}(z_i\mid O_t).
\]

Oracle korzysta wyłącznie z aktualnego snapshotu i znanych parametrów generatora. Zrealizowane latentne \(z_i\) nie są obserwacją oracle ani wejściem żadnego modelu. Wyniki i metryki dla atomów materializowanych oraz placeholderów raportuje się oddzielnie.

Oracle jest referencją matematyczną dla PRE-00. Nie jest pełnym modelem komponentowym, modelem produkcyjnym, „ground truth” dyskusji ani opisem prawdziwego stanu społecznego.

## 10. Tryb pełnego kontekstu

Pełny model jest funkcją całego aktualnego snapshotu:

\[
\widehat S_t^{full}=F_\theta(O_t).
\]

Model widzi \(O_t\), ale nie widzi przyszłych zdarzeń, prawdziwych latentnych stanów ani posterioru oracle jako wejścia. Tryb pełny estymuje \(S_t^\star\) dla aktualnie obserwowanego snapshotu. Jest predyktorem uczonym względem oracle, a nie samym oracle.

## 11. Tryb przyrostowy

Model przyrostowy aktualizuje stan według reguły:

\[
\widehat S_t^{inc}
=
U_\phi(
\widehat S_{t-1}^{inc},
\omega_t,
K_t^B
).
\]

Tutaj \(\omega_t\) jest bieżącym zdarzeniem ingestu, a \(K_t^B\) opcjonalnym kontekstem ograniczonym budżetem \(B\). Dla minimalnego MVP dopuszczalne jest \(B=0\).

Tryb przyrostowy nie może odczytywać całego snapshotu. Wyjątkiem jest konfiguracja jawnie oznaczona jako baseline `full`; taka konfiguracja należy semantycznie do trybu pełnego i nie może być raportowana jako wynik przyrostowy.

## 12. Pole retrospektywnej rewizji

Dla atomów materializowanych przed bieżącym zdarzeniem pole rewizji średniej oracle wynosi:

\[
R_t^\star(i)
=
\mu_{i,t}^\star-\mu_{i,t-1}^\star,
\qquad i\in V_{t-1}^{mat}.
\]

Zmiana niepewności jest zdefiniowana analogicznie:

\[
R_{t,\Sigma}^\star(i)
=
\Sigma_{i,t}^\star-\Sigma_{i,t-1}^\star.
\]

W PRE-00 obowiązują następujące decyzje:

- nowo dodany lub właśnie materializowany atom nie należy do retrospektywnego pola w tym samym kroku;
- pole jest mapą wyrównywaną przez stabilne `node_id`, nigdy przez pozycję w macierzy;
- w MVP pole jest pełne dla wszystkich atomów z \(V_{t-1}^{mat}\), również gdy zmiana jest zerowa;
- pole opisuje rewizję reprezentacji lub posterioru po nowej obserwacji, a nie wpływ społeczny ani przyczynowy.

Dla stanu modelowego `revision` stosuje tę samą dziedzinę identyfikatorów i tę samą operację różnicy do odpowiednich estymat. Referencyjne \(R_t^\star\) zawsze pochodzi z dwóch kolejnych stanów oracle.

## 13. Poziomy reprezentacji

PRE-00 rozróżnia:

- niezmienną obserwację atomu \(y_i\), ujawnianą najwyżej raz;
- latentny stan generatywny \(z_i\), dostępny wyłącznie generatorowi i ewaluacji diagnostycznej, nie modelom;
- posteriorowy stan oracle \((\mu_{i,t}^\star,\Sigma_{i,t}^\star)\), zależny od \(O_t\);
- estymowany kontekstowy stan modelu, zależny od dozwolonego wejścia danego trybu;
- opcjonalną pamięć komponentu w modelu przyrostowym, która jest mechanizmem modelu, a nie stanem oracle.

Stan komponentu jest strukturą stanów przypisanych do stabilnych identyfikatorów węzłów, opcjonalnie wraz z pamięcią modelu. Nie jest definiowany jako jeden globalny embedding.

## 14. Inwarianty

Każda późniejsza implementacja PRE-00 musi spełniać następujące inwarianty:

- **Brak future leakage:** wynik w kroku \(t\) zależy wyłącznie od informacji dozwolonej w tym kroku.
- **Append-only:** ingest w MVP wyłącznie dodaje wiedzę obserwowaną lub materializuje placeholder; nie usuwa ani nie nadpisuje wcześniej ujawnionej informacji.
- **Rozdzielenie widoczności:** pola model-visible i oracle-only mają osobne kontrakty i nie mogą być mieszane.
- **Stabilna tożsamość:** węzły są identyfikowane przez stabilne `node_id`, także podczas materializacji placeholdera.
- **Permutation invariance:** przypadkowa numeracja i kolejność przechowywania węzłów nie zmieniają snapshotu semantycznego, oracle ani wyniku modelu po odpowiednim wyrównaniu przez `node_id`.
- **Path convergence:** ten sam końcowy snapshot daje ten sam stan oracle, z dokładnością przyjętej tolerancji numerycznej, niezależnie od kolejności ingestu prowadzącej do tego snapshotu.
- **Zależność stanów pośrednich od ścieżki:** różne kolejności ingestu mogą tworzyć różne snapshoty, stany oracle i rewizje w krokach pośrednich.
- **Telescoping revision:** dla atomu materializowanego przez cały przedział \([a,b]\), \(\sum_{t=a+1}^{b}R_t^\star(i)=\mu_{i,b}^\star-\mu_{i,a}^\star\), a analogiczna równość zachodzi dla \(R_{t,\Sigma}^\star(i)\). Sumuje się tylko kroki, w których atom należy do dziedziny pola.
- **Idempotencja:** ponowne zastosowanie identycznej, już uwzględnionej obserwacji lub krawędzi nie zmienia snapshotu ani oracle.
- **Zakazane przecieki generatora:** model nie może korzystać z `branch_id`, latentnego \(z_i\), przyszłego grafu ani przyszłych obserwacji, nawet jeśli pola te istnieją w generatorze lub rekordzie audytowym.

## 15. Minimalne interfejsy logiczne

Poniższe sygnatury określają przepływ danych, a nie implementację klas:

```text
apply_event(snapshot: ObservedSnapshot, event: IngestEvent)
  -> ObservedSnapshot

oracle(snapshot: ObservedSnapshot)
  -> OracleState

full_model(snapshot: ObservedSnapshot)
  -> FullModelState

incremental_update(
  previous_state: IncrementalModelState,
  event: IngestEvent,
  retrieved_context: Optional[ContextWithBudgetB]
) -> IncrementalModelState

revision(
  previous_state: NodeAlignedState,
  current_state: NodeAlignedState,
  stable_node_ids: Sequence[node_id]
) -> RevisionField
```

`stable_node_ids` dla retrospektywnego pola w kroku \(t\) jest dokładnie zbiorem \(V_{t-1}^{mat}\), przedstawionym w ustalonym porządku transportowym. Semantyka wyniku pozostaje mapą po `node_id`.

## 16. Warunki poprawności PRE-00

Kontrakt jest wystarczający wtedy, gdy pozwala jednoznacznie zaprojektować późniejsze:

- kontrakty danych i walidację widoczności pól;
- syntetyczny generator procesu i grafu;
- dokładny oracle posterioru;
- replay zdarzeń, w tym child-before-parent i materializację placeholderów;
- metryki stanu, niepewności oraz pola rewizji, osobno dla węzłów materializowanych i placeholderów;
- modele pełnego i przyrostowego kontekstu bez pomieszania ich wejść i ról.

Poprawna realizacja musi dodatkowo umożliwiać testowanie wszystkich inwariantów z sekcji 14 oraz jednoznaczne wyrównanie stanów i rewizji przez `node_id`.

## 17. Decyzje odłożone

Odłożone kwestie są nieblokujące dla kontraktu PRE-00:

- konkretne rozmiary latentów;
- rodzina generatora G2;
- architektura sieci;
- liczba slotów pamięci;
- strategia retrievalu w ramach budżetu \(B\);
- późniejsze dane tekstowe i rzeczywiste;
- skalowalne pole rzadkie lub patchowe.

Podstawowe definicje snapshotu, oracle, trybów modelu i pola rewizji nie są odłożone.

**Decyzje zamrożone / odłożone / odrzucone**

| status | decyzje |
|---|---|
| zamrożone | wektorowy atom; DAG; niezależne porządki emisji, ingestu i relacji; child-before-parent; placeholder resolution; dokładny posterior oracle; osobne tryby full i incremental; pełne atomowe pole rewizji po `node_id`; inwarianty z sekcji 14 |
| odłożone | wyłącznie siedem nieblokujących kwestii wymienionych w tej sekcji |
| odrzucone w PRE-00 | tekst i multimodalność; dane rzeczywiste; etykiety semantyczne; split/merge; claimy społeczne i przyczynowe; produkcyjna optymalizacja; predykcja przyszłości jako cel podstawowy |
