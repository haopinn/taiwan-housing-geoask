# CI 流程

<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->

圖取自 [ci.yml](../.github/workflows/ci.yml) 的步驟與 `if` 條件。任何一步出錯，該 job 就失敗。

```mermaid
flowchart TB
    trigger(["push（main）、pull_request"])
    subgraph j0["Lineage"]
        j0s0["Check out"]
        j0s1["Set up uv"]
        j0s2["Check lockfile"]
        j0s3["Install dlin"]
        j0s4["Generate lineage"]
        j0s5{"產生的文件有變動？"}
        j0s6["Upload the regenerated files (the author of a fork PR downloads and commits them)"]
        j0s7{"是 PR<br/>且分支在本 repo（不是 fork）<br/>且分支不是 main？"}
        j0s8["Commit the regenerated files to the PR (the new run that this starts can pass)"]
        j0s9["Fail this run because its files were out of date"]
        j0s10(["Lineage 失敗"])
        j0s9 --> j0s10
        j0s8 --> j0s9
        j0s7 -->|是| j0s8
        j0s7 -->|否| j0s9
        j0s6 --> j0s7
        j0s5 -->|是| j0s6
        j0s11(["Lineage 通過"])
        j0s5 -->|否| j0s11
        j0s4 --> j0s5
        j0s3 --> j0s4
        j0s2 --> j0s3
        j0s1 --> j0s2
        j0s0 --> j0s1
    end
    subgraph j1["Test"]
        j1s0["Check out"]
        j1s1["Set up uv"]
        j1s2["Run tests"]
        j1s3(["Test 通過"])
        j1s2 --> j1s3
        j1s1 --> j1s2
        j1s0 --> j1s1
    end
    trigger --> j0s0
    skip1(["Test 跳過"])
    ask1{"是 push？"}
    ask1 -->|是| j1s0
    ask1 -->|否| skip1
    j0s11 --> j1s0
    j0s10 --> ask1
```

## Test 跑哪些測試

取自 [tests/conftest.py](../tests/conftest.py)：

> On pull requests that only change documentation (docs/ or a Markdown file at the root), run only the tests that read it (DOC_TESTS). CI sets SKIP_UNAFFECTED_TESTS=true for pull requests only. Other pull requests, pushes to main and local runs test everything.

每個測試檔在保護什麼，見 [測試在保護什麼](tests.md)。

## Lineage 產生器的測試

說明取自 [tests/test_lineage.py](../tests/test_lineage.py) 各測試的 docstring。

| 測試 | 驗什麼 |
|---|---|
| `test_dlin_must_match_manifest` | dlin 的圖少了節點、少了依賴或方向相反時，改用 manifest 自己畫。 |
| `test_manifest_order_does_not_change_documents` | manifest 的排列順序不影響產生的文件。 |
| `test_drift_check` | dbt 模型增加、移除或改依賴後，檢查會失敗；重新產生後通過。 |
| `test_python_dependency_drift` | Python 流程的依賴宣告改變時，只有資料流程那份過期。 |
| `test_chat_graph_drift` | 問答流程少一條分支、改分支條件或改節點說明，檢查都會失敗；節點沒有說明就不產生文件。 |
| `test_chat_examples_use_every_edge` | 頁面上的例子走過正式問答流程的每一條線，並涵蓋四種 status。 |
| `test_ci_diagram_follows_the_conditions` | 隨機組合步驟與條件：沿著 CI 圖走到的步驟和結果，等於逐步判斷 `if` 的結果。 |
| `test_ci_diagram_shows_what_follows_a_failed_job` | 前一個 job 失敗時，後面的 job 畫成跳過；它的 `if` 允許失敗後仍執行時，改畫出該條件的判斷。 |
| `test_ci_page_refuses_what_it_cannot_draw` | `ci.yml` 出現沒解釋過的條件或設定時，產生器報錯，不會畫出錯的圖。 |
| `test_tests_page_has_one_row_per_file` | 任何說明文字都讓每個測試檔在自己的組別下恰好佔一列；檔案的排列順序不影響頁面。 |
| `test_tests_page_refuses_a_file_that_does_not_say_what_it_protects` | 測試檔沒寫說明、沒寫組別或組別不存在時，產生器報錯，並一次列出所有這樣的檔案。 |
