# 03 Excel/VBAによるSharePoint接続 詳細設計

> **単体検証済み**: ユーザーによるVBAコンパイルと検証用ファイルでの手動確認、
> Python経由の保存・終了確認が完了している。確認内容と未検証事項は18節を参照。
> 比較用ブックを複製前に閉じる変更は実Excelで未検証。最新版 `.bas` を管理用 `.xlsm` へ反映し、
> 保存・保存後検証と終了確認を許可された検証用ファイルで行う。
> 02と既存GUIの方式選択へ接続済み。配布と02経由の実環境保存は未検証。
>
> 新方式では、SharePoint URL、3-3結果、対象シート、取得時コピー、期待情報を渡す。
> 対象シートの取得時との差分は真偽値のみ通知し、比較不能なら停止する。参照付替えに
> 失敗した場合は旧シートを削除しない。AutoSaveをオフにできなければ差し替えず、
> 保存成功後のみ元がオンだった場合に復元する。切替・復元による追加影響は未調査。
> 保存後の確認は対象シート・一時旧シートの不在・保存完了に限り、サーバー反映は保証しない。
> 02では保存・検証とExcel終了が確認できた場合のみ `applied` とし、不明なら
> `in_progress` を維持する。自動再試行・自動ロールバックは行わない。
> 新方式の成功JSONには、取得時コピーからの対象シート差分を示す
> `target_sheet_changed` と、操作前にAutoSaveがオンだったかを示す `auto_save_was_on` を
> 真偽値で含める。結果欠落・不正は保存成否不明とする。01／02コピーの比較は、
> 保存直前のシート比較とは別に `workbook_compare.py` を使用する。

## 1. 目的

既存のローカル／SMB処理を維持したまま、SharePointファイルの取得・更新に
`Python → Excelデスクトップ → VBA` を追加で利用できるようにする。

本設計の対象は、次の2点である。

- 01_StartScheduleで将来再利用できるSharePoint読み取り共通部
- 02_UpdateScheduleで将来利用するSharePointブックの対象シート更新

02と既存GUIの内部方式選択に接続する。01への接続、GUI画面の追加と配布は後続作業とする。

Microsoft Graph、OneDrive同期、SharePoint API、Power Automateは使用しない。
既存のGraph関連コードは削除しないが、本方式からGraphへ自動フォールバックせず、今回の新規対応範囲にも含めない。

## 2. 設計方針

| 項目 | 方針 |
|---|---|
| ローカル／SMB/UNC | 既存の `FileSystemWorkbookStore` とファイル操作を変更しない |
| SharePoint取得 | ExcelでURLを開き、`SaveCopyAs` でローカルへ保存する |
| SharePoint反映 | 既存ブックの対象1シートを3-3結果から差し替え、既存ブックを保存する |
| リネーム・新規公開・削除 | 実装しない |
| 排他制御 | SharePoint側の排他は保証しない。成否不明時は停止する |
| 全バイト比較 | Excel/VBA方式では使用しない |
| 認証 | Excelに保持されたサインイン状態を利用する |
| 状態管理 | 02の既存 `ready` / `in_progress` / `applied` を使用する |

02のVBA方式は、次の意味になる。

```text
SharePoint AをExcelで開く
  → ローカル作業コピーを作成
  → 既存3-1、3-2、3-3をPythonで実行
  → ローカル結果ブックを作成
  → 取得時コピーと対象シートを比較
  → 既存ブックの対象シートを差し替えて保存・Excel内で検証
  → 専用ワーカー・Excelの終了確認
  → applied
```

これは既存Graph設計の次の処理とは異なる。

```text
SharePoint A
  → _SU_Others.xlsx へリネーム
  → ローカル処理
  → 元名Aを新規作成
  → _SU_Others.xlsx を削除
```

VBA方式は既存URLへの上書きを意図するため、リネームによる簡易ロック、
既存名を上書きしない新規公開、旧ファイルの削除は行わない。
SharePoint上のアイテムID、履歴、メタデータの扱いは既存Graph方式と同等とは限らない。

## 3. 対象と非対象

### 3.1 対象

- `.xlsx`、`.xlsm`
- Excelデスクトップで直接 `Workbooks.Open` できるHTTPSのSharePoint URL
- 管理用 `.xlsm` のマクロをPythonの `Application.Run` から呼び出すこと
- 01で将来使用できるブック情報取得とローカルコピー取得
- 対象1シートの差し替え、保存、最低限のExcel内検証
- Python側の単体テストと、承認された検証用ファイルでの手動検証

### 3.2 非対象

- 共有リンクからGraph URLへの解決
- Excelで直接開けない共有リンク形式の全面対応
- OneDrive同期フォルダーの利用
- SharePoint上のファイル名変更、削除、排他的ロック作成
- 他利用者の共同編集状態の確実な検知
- ETag等を使用した競合制御
- 同時作成を排他的に防ぐ新規ファイル公開
- 元ファイル全体の新規公開
- VBA方式からGraph方式への自動切替
- Excel操作後の全ブックバイト比較
- 01・配布への接続、GUI画面の追加、URL再オープン比較、サーバー反映確認
- 実同時編集、デスクトップExcelでの他利用者の編集

## 4. 構成

次は01への後続接続も含む構成案である。02とGUIの内部方式選択は接続し、配布は行わない。

```text
update_schedule/gui.py
  └─ backend選択
      ├─ FileSystemWorkbookStore             # ローカル／SMB/UNC、既存
      ├─ SharePointWorkbookStore             # Graph、既存コード
      └─ ExcelComRunner                      # Excel/VBA
           └─ 専用子プロセス
                └─ ExcelVbaWorker
                    └─ 管理用 SharePointOperations.xlsm
                         ├─ Inspect
                         ├─ SaveCopyAsLocal
                         └─ SaveWorkbookAndVerify

update_schedule/orchestrator.py
  └─ Pythonのローカルブック比較            # 01／02コピーを比較
```

01の将来接続は、次のようにする。

```text
FileSource
  ├─ LocalFileOperation
  ├─ GraphFileOperation                     # 既存
  └─ ExcelVbaSharePointOperation            # 共通の読み取りAPIを実装
```

Excel/VBAクラスは `common/file_operation_sharepoint.py` の全メソッドを模倣しない。01が実際に必要な読み取り契約と、02が必要なブック保存契約だけを持つ。

## 5. 配置

| ファイル | 配置 |
|---|---|
| 管理用マクロソース | リポジトリ内の `excel/SharePointOperations.bas` |
| 管理用マクロブック | アプリ配置ディレクトリ配下、例: `excel/SharePointOperations.xlsm` |
| 設定ファイル | 既存の `config/plan_assist.config.txt` |
| ローカル作業物 | 既存の `Work/YYYYMMDD/steps` |

対象業務ブックにはマクロを埋め込まない。01と02は、同じ管理用 `.xlsm` を利用する。

VBAソースは `.bas` を正とし、バージョン管理する。ExcelのVBAエディターで
`.bas` を管理用ブックにインポートし、`.xlsm` として保存して配布する。
ソース変更時は管理用ブックの既存モジュールを差し替え、コンパイルと動作を確認する。
実行時の自動インポートは行わない。

マクロブックは処理開始前に次を確認する。

1. ファイルが存在する。
2. `.xlsm` である。
3. Excelから開ける。
4. 02処理手順の `Inspect` を実行し、対象URLの情報を取得できる。

`Inspect` は02手順の対象情報取得と事前確認を兼ね、別途呼び出さない。
更新マクロを事前確認のために呼び出さない。`SaveCopyAsLocal` または
`SaveWorkbookAndVerify` が呼び出せない場合は実行時にエラーとして通知する。

## 6. 設定

`common/plan_settings.py` の既知キーへ次を追加する。

| キー | 既定値 | 内容 |
|---|---:|---|
| `sharepoint_backend` | `excel_vba` | SharePoint処理方式。初回対象は `excel_vba`。既存Graphコードを明示利用する場合は `graph` |
| `excel_macro_path` | `../excel/SharePointOperations.xlsm` | 設定ファイルからの相対パス、または絶対パス |
| `excel_visible` | `false` | 検証・認証確認時にExcelを表示する |
| `excel_timeout_seconds` | `120` | 1マクロ呼出しのタイムアウト |

例:

```text
sharepoint_backend = excel_vba
excel_macro_path = ../excel/SharePointOperations.xlsm
excel_visible = false
excel_timeout_seconds = 300
```

設定値の規則:

- `sharepoint_backend` の未知値はエラーとする。
- `excel_macro_path` は設定ファイル基準で解決する。
- `excel_visible` は `true` / `false` として解釈する。
- `excel_timeout_seconds` は1以上の整数とする。
- `tenant_id`、`client_id` はVBA方式では使用しない。Graph既存コードのために削除しない。

## 7. Python公開契約

### 7.1 共通Excelランナー

追加クラス例:

```python
class ExcelComRunner:
    def run_macro(self, name: str, *arguments: object) -> ExcelMacroResult: ...
```

責務:

- マクロ1回につき専用の子プロセスを起動する。
- 入力と結果は、その呼出し専用の一時フォルダー内のJSONファイルで受け渡す。
  GUI用exeの標準入出力には依存せず、終了後に一時ファイルを削除する。
- 起動方法は実行形態に応じて切り替える。
  - ソース実行: `sys.executable -m common.excel_vba_worker`
  - exe実行: `sys.executable --excel-vba-worker`
- 両方式とも引数で一時フォルダーを指定し、同じ `excel_vba_worker` を実行する。
  exeのワーカーモードではGUIを起動せず、結果を書いて終了する。
- `excel_timeout_seconds` を超えた場合、専用子プロセスを終了する。
- 子プロセス内で `pythoncom.CoInitialize()` を実行する。
- 子プロセス内で
  `win32com.client.DispatchEx("Excel.Application")` により専用Excelを起動する。
- 管理用 `.xlsm` を開き、`excel.Application.Run()` を呼び出す。
- 戻り値のJSONを検証してPythonの型へ変換する。
- 管理用ブックを `SaveChanges=False` で閉じる。
- 通常終了・処理例外時はExcelを終了し、COMを解放する。強制終了時は
  ワーカー内の後処理に依存せず、13節の方法で専用Excelの終了を試みる。

exe実行時は `launchers/launch_update_schedule.py` がワーカーモードを
通常のGUI起動より先に判定する。01への接続は後続作業とし、01のexeにも
同じワーカーモードを追加する。

`Inspect` または `SaveCopyAsLocal` のタイムアウトは、
SharePointへの保存を開始しないため `error` とする。`SaveWorkbookAndVerify` のタイムアウトは
保存開始前か保存後かを確定できないため `unknown` とする。同期的なCOM呼出し
にはPython側から安全な中断APIがないため、worker thread内で直接待機する
設計は採用しない。

### 7.2 共通SharePoint読み取り契約（後続構成案）

```python
@dataclass(frozen=True)
class ExcelWorkbookInfo:
    name: str
    extension: str
    sheet_names: tuple[str, ...]
    has_vba: bool

class ExcelVbaSharePointOperation:
    def inspect(self, url: str) -> ExcelWorkbookInfo: ...

    def save_copy_as_local(
        self,
        url: str,
        destination: Path,
    ) -> ExcelWorkbookInfo: ...
```

01は将来、共有URLを受け取り `inspect()` と `save_copy_as_local()` を使う。
これは、現在の `FileSource.fetch()` が返す「ローカルパスと元ファイル名」と同等になるよう接続する。

### 7.3 シート保存契約

```python
@dataclass(frozen=True)
class ExcelSheetSaveResult:
    target_sheet_changed: bool
    auto_save_was_on: bool

class ExcelComRunner:
    def save_sheet_and_verify(
        self,
        url: str,
        result_path: Path,
        sheet_name: str,
        reference_path: Path,
        expected: ExcelWorkbookInfo,
    ) -> ExcelSheetSaveResult: ...
```

`expected` は取得時に確認した対象名・拡張子・シート名・VBAプロジェクト有無とする。
`reference_path` は3-3入力となった取得時コピーとする。変更セル一覧は要求しない。
差分は真偽値のみ返し、保存・検証とExcel終了が成功した場合のみ結果を返す。
失敗や成否不明は12節の例外で通知する。

01／02コピーの比較は、ExcelランナーやVBAを呼ばないPython関数で行う。

```python
from pathlib import Path
from typing import TypedDict

class WorkbookComparison(TypedDict):
    changed: bool
    added: list[str]
    removed: list[str]
    modified: list[str]

def compare_workbooks_ignoring_copy_changes(
    reference: Path,
    work_copy: Path,
) -> WorkbookComparison: ...
```

`reference` は01コピー、`work_copy` は02コピーとする。`added` は02側のみ、
`removed` は01側のみのZIP内部ファイル、`modified` は両側にあるが11節の
比較結果が異なる内部ファイルを、それぞれ名前順で返す。いずれかが空でなければ
`changed=True` とする。比較できない場合は例外を通知する。
対象シートの存在確認はこの関数の役割に含めず、別途実施する。

## 8. VBA公開マクロ

すべてのマクロは管理用ブックの標準モジュールに置く。戻り値はJSON文字列とする。

### 8.1 共通JSON

すべての結果に次を含める。

```json
{
  "ok": true,
  "status": "ok",
  "error_code": "",
  "message": ""
}
```

`status` は次のいずれかとする。

| status | 意味 |
|---|---|
| `ok` | 操作と確認が完了した |
| `error` | SharePointを変更していないことが確定している失敗 |
| `unknown` | 保存開始後にSharePointの変更有無を確定できない、または保存後の検証が失敗した |

`Inspect` と `SaveCopyAsLocal` の成功結果には、共通項目に加えて元ブックの
`name`、小文字で先頭に `.` を含む `extension`、順序付きの `sheet_names`、
真偽値の `has_vba` を含める。`SaveCopyAsLocal` のコピー名は指定先のファイル名で
確認するが、返す `name` はコピー元の名前である。

`SaveWorkbookAndVerify` の `expectationJson` は、上記4項目だけを持つJSONオブジェクト
とする。項目不足、重複、不明な項目、型や拡張子の不正は保存前エラーとする。
成功結果には `target_sheet_changed`、`save_completed`、`auto_save_was_on`、
`auto_save_restored` を真偽値で含める。`auto_save_restored` は元がオンで復元を
確認できたときのみ真とする。保存開始後の失敗は `unknown` とし、
検証失敗は `verification_failed`、AutoSave復元失敗は `autosave_restore_failed`、
その他の保存開始後の失敗は `publication_unknown` とする。

### 8.2 `Inspect`

入力:

```vb
Inspect(ByVal sharePointUrl As String) As String
```

処理:

1. URL形式を確認する。
2. `Workbooks.Open` で読み取り専用として開く。
3. ファイル名、拡張子、シート名、VBA有無を取得する。
4. `.xlsx` または `.xlsm` でない場合はエラーとする。
5. `SaveChanges:=False` で閉じる。
6. JSONを返す。

書込み、リネーム、削除は行わない。

### 8.3 `SaveCopyAsLocal`

入力:

```vb
SaveCopyAsLocal(
    ByVal sharePointUrl As String,
    ByVal destinationPath As String
) As String
```

処理:

1. URLを `Workbooks.Open` の `ReadOnly:=True`、`UpdateLinks:=0` で開く。
2. 対象拡張子とコピー先拡張子が一致することを確認する。
3. コピー先の親フォルダーが存在することを確認する。
4. `SaveCopyAs` でローカルへ保存する。
5. コピーをExcelで読み直し、名前・拡張子を確認する。
6. SharePoint元ブックは保存せず閉じる。
7. ブック情報をJSONで返す。

既存コピー先は、Pythonが処理開始前に正規の作業ファイルとして退避または置換管理する。VBAが任意のローカル既存ファイルを無条件に上書きしない。
VBAは一時フォルダー内へ `SaveCopyAs` した後、上書きしない指定でコピー先に配置し、
一時ファイルを削除する。保存後の確認では、コピー元を閉じてからコピーを開く。

### 8.4 `SaveWorkbookAndVerify`

入力:

```vb
SaveWorkbookAndVerify(
    ByVal sharePointUrl As String,
    ByVal resultPath As String,
    ByVal sheetName As String,
    ByVal referencePath As String,
    ByVal expectationJson As String
) As String
```

処理:

1. URLと期待情報を検証し、既存ブックを書込み可能・リンク更新なしで開く。
   結果・取得時コピーは同名衝突を避ける一時コピーを読み取り専用で開く。
2. ブック情報と対象シートを確認し、AutoSaveがオンならオフにして確認する。
3. 取得時コピーと差し替え直前の対象シートを比較し、差分があっても続行する。
   比較不能なら停止する。比較用ブックを保存せず閉じ、終了確認後に一時コピーを削除する。
   終了または削除に失敗した場合はシートの複製・保存を行わない。
4. 旧シートを一時名に変更し、結果の対象シートを同じ位置へコピーする。
   数式・名前・グラフ・入力規則の参照を付け替え、失敗や参照残存時は旧シートを削除しない。
5. 差し替え内容を確認して旧シートを削除し、既存ブックの `Save` を呼び出す。
   保存完了後、元がオンならAutoSaveをオンに戻し確認する。
6. 同じExcel内で対象シート、一時名の旧シート不在と保存完了を確認して閉じる。

Pythonの公開契約では `SaveWorkbookAndVerify` を1操作として扱う。
worker内部では、VBAプロジェクト付き対象ブックへVBA内から直接シートをコピーすると
VBAへ制御が戻らない場合があるため、次の順序で実行する。

1. VBAの `PrepareWorkbookReplacement` で、旧シート名変更までを実行して状態を保持する。
2. workerが同じ専用ExcelプロセスでPython COMの `Worksheet.Copy` を1回実行する。
3. VBAの `CompleteWorkbookAndVerify` で準備状態を照合し、参照付替え、検証、保存、
   保存後検証、終了処理を行う。
4. コピー前後の失敗時は `AbortWorkbookReplacement` で変更を保存せず状態を回収する。
5. 参照残存確認では `UsedRange.Cells` の全セル取得ではなく、`Range.Find` で
   旧シート名とコピー元ブック名を直接検索する。

`SaveWorkbookAndVerify` はworkerへ送る論理操作名として維持する。VBAから直接この
関数を呼び出す経路は使用せず、workerを経由しない直接呼出しは保存前エラーとする。

保存開始後の例外や検証失敗、保存開始の有無を判定できないタイムアウトは
`unknown` とし、自動再試行・自動ロールバックは行わない。
AutoSaveの切替・復元による追加影響は未調査であり、サーバー反映は保証しない。
数式比較には `Range.Formula2` を使用する。一時コピーの削除失敗も通知する。
ワーカーの強制終了時は後処理が実行されず、一時フォルダー
`plan_assist_vba_*` が残る場合があるため、終了確認後に手動で確認する。

### 8.5 AutomationSecurity

`PrepareExcel` では対象ブックを開く前に `AutomationSecurity=3` とし、
後処理の `RestoreExcel` で元の値へ戻す。
シート複製はPython COMの `Worksheet.Copy` を、VBAマクロの実行外で1回だけ行う。
比較、参照付替え、入力規則復元、保存、保存後検証はVBA処理を再利用する。

比較用ブック終了と今回の分割経路を含む保存・保存後検証は、VBAプロジェクト付きの
ローカル `.xlsm` で確認済みである。許可された検証用SharePointファイルでの確認は未実施。

## 9. 02_UpdateScheduleの処理手順

### 9.1 ローカル／SMB/UNC

現行の `FileSystemWorkbookStore` をそのまま使用する。以下の02二重実行防止を除き、
処理、状態遷移、バイト比較を変更しない。

### 9.2 02の二重実行防止

全方式で、対象回の選択後、対象ブック操作・状態確認・途中成果物の退避より前に、
同一PC上の同一対象回に対する非待機のWindows名前付きmutexを取得する。
名前は対象回ディレクトリの正規化済み絶対パスから生成し、Windowsのセッションを
またいで同じ対象回を識別する。取得できない場合は理由を通知し、処理を開始しない。
取得したmutexは処理終了時に解放する。放棄されたmutexを取得した場合も状態ファイルを
確認し、`in_progress` の自動再実行は行わない。

この制御は同一PC上の02同士に限り、SharePoint上の他利用者の編集や別PCの02を排他しない。

### 9.3 SharePoint + `excel_vba`

既存GUIは `sharepoint_backend` が `excel_vba` の場合、この経路を選択する。
GUI画面の追加や配布は行わない。

1. 設定、管理用 `.xlsm`、COMライブラリの利用可否を確認する。Excelの起動確認は
   手順5の `Inspect` で行う。
2. 9.2のmutexを取得し、対象回の状態を確認する。
   - `applied`: 「反映済み、更新なし」として終了する。
   - `in_progress`: 自動再実行せず終了する。
   - `ready`: 続行する。
3. 途中成果物を必要に応じて `history` へ退避する。
4. 最初のExcelワーカー起動前に状態を `in_progress` にする。
5. `Inspect` でURL、ファイル名、拡張子、シート名を確認する。この操作で
   マクロブックの起動確認も兼ねる。
6. `SaveCopyAsLocal` で `steps/02_SU_Others.{xlsx,xlsm}` を作成する。
7. 対象シートの存在を両コピーについて別途確認し、
   Pythonの `compare_workbooks_ignoring_copy_changes()` に01コピー、02コピーを渡す。
   11節に従い比較結果を判定する。
   - 差異がある場合は「計画開始後に変更された可能性あり」として警告し、処理は続行する。
   - 必須シート不足、比較不能、コピー不正は停止する。
8. 既存の3-1を実行する。
   - `not_finished` の場合、本処理がSharePointを変更していないことを確認し、
     状態を `ready` に戻す。
9. 既存3-2、3-3を実行し、`02_SU_Others_rewritten.{xlsx,xlsm}` を作成する。
10. `write_su_others()` の警告・競合を既存どおり判定する。
11. `SaveWorkbookAndVerify` へURL、結果ブック、対象シート名、取得時コピー、期待情報を渡す。
12. Excel内での保存・検証が成功し、専用ワーカー・Excelの終了を確認できた場合だけ
    `applied` にする。
13. 結果をGUIへ返し、mutexを解放する。

## 10. 対象シートの受け渡し

3-3の対象シート名はPythonからVBAへ渡す。VBAへ業務固有のシート名を固定しない。

VBA方式では `su_sheet` の指定値、未指定なら3-3の既存既定値 `予定表_2026` を、
3-3と保存処理の両方に渡す。02が複数シートを処理する要件は追加しない。

更新前に次を確認する。

- 元ブックに対象シートが1つだけ存在する。
- 結果ブックに対象シートが1つだけ存在する。
- 取得時コピーに対象シートが1つだけ存在する。
- シートの可視状態が3-3の前提と一致する。
- 対象シートのみを差し替え、対象外シートは置換しない。

## 11. 比較仕様

### 11.1 01入力コピー／02作業コピー

Excel/VBA方式ではブックファイル全体のバイト比較を行わず、Pythonで
`.xlsx` / `.xlsm` のZIP内部ファイルを比較する。比較対象は対象シートに限定しない。
ファイルの追加・削除を検出し、共通するファイルは次の例外を除き内容のバイト列を比較する。
ZIPコンテナ自体の圧縮形式、エントリ順序、日時などは比較しない。

| 内部ファイル | 比較方法 |
|---|---|
| `customXml/itemProps1.xml` | XMLとして比較し、属性の順序と、`datastoreItem`・`schemaRefs` 内の要素間の整形用空白を無視する。`schemaRefs` の子が `schemaRef` のみで、空白を保持する指定がない場合は、その子要素の順序も無視する。参照内容・個数、`itemID`、その他の内容は比較する。コメントや想定外の子要素がある場合などは子要素の順序を維持する |
| `docProps/core.xml` | XMLとして比較し、`dcterms:modified` の値のみを無視する。要素の有無やその他の内容は比較する |
| `xl/workbook.xml` | XMLとして比較し、`xr:revisionPtr` の `documentId` の値のみを無視する。属性の有無やその他の内容は比較する |
| `xl/vbaProject.bin` | OLEのルート、ストレージ、ストリームの存在・種類・CLSIDとストリーム内容を比較する。OLE内の作成・更新日時は比較しない。`PROJECT` ストリームでは `ID`、`CMG`、`DPB`、`GC` の値のみを無視し、その他の内容は比較する |

上記の3つのXMLは解析して比較し、XML宣言や属性順序などの表現差も吸収する。
`schemaRef` の順序を無視する際も重複数や各要素の属性・内容は保持して比較する。
上記以外のZIP内部ファイルはバイト単位で比較する。VBAプロジェクトの
OLEコンテナの物理配置や、上記以外のOLEディレクトリメタデータは比較しない。

01／02コピーに差異があれば警告して処理を続行する。コピーの時点が異なるため、
除外した日時・識別子・VBA保護／パスワード／表示状態の実際の変更は検知できない。
ZIP内部ファイルの差異には、対象外シート、書式、名前定義、VBAなどの変更も
含まれ得るが、バイト差だけでは変更の意味を判定できず、コピーやExcelの再保存に
伴う誤警告もあり得る。一致してもブックの意味的な完全一致や変更がなかったことは
保証しない。コピー取得から保存までの同時更新も検知・防止できない。

未対応形式、ZIP破損、同名エントリ重複、構成情報不足、XML／OLEの解析不能、
`PROJECT` の必須項目不足・不正などは一致扱いにせずエラーとして停止する。
内部ファイルの追加・削除と比較不能は区別する。
構成情報は `[Content_Types].xml` とルートのリレーションからブック本体を特定し、
ブック形式の宣言と本体XMLのルートを確認する。パッケージ全体の完全性や
すべてのリレーション・シートの妥当性を検証するものではない。

実装にあたっては `update_schedule/test_compare_excel.py` の試作を参考に、
通常のアプリコードとして比較関数を配置する。ZIPエントリ読み込み時に破損を検出し、
破損検査だけの重複読み込みは行わない。`.xlsm` のVBA解析には `olefile` が
必要であり、実行環境と配布用ビルドに含める。依存関係が利用できない場合は
比較不能として通知する。

### 11.2 保存直前と保存後の対象シート

取得時コピーと保存直前の対象シートについて、使用範囲の値・数式と図形名を
VBAで比較する。差分は真偽値のみ通知し、差分があっても処理を続行する。
比較不能なら停止する。01／02コピーの比較とは用途が異なる。

保存前後は結果の対象シートと差し替えたシートの値・数式・図形と入力規則を確認し、
保存後は旧シートの不在とExcel内での保存完了も確認する。数式セルの計算値は、
対象外シートの現在値を参照するため結果ブックと異なり得る。
Excelがシートコピー時に図形名を再付番するため、コピー後・保存後の図形比較では
図形名ではなく、種類・位置・サイズを比較する。取得時コピーと保存直前の変更検知では
従来どおり図形名も比較する。
コピー後に入力規則が元と意味的に一致する場合は削除・再設定を行わず、
一致しない入力規則だけを復元する。これにより不要な入力規則更新を避けるが、
共同編集中のSharePoint保存を保証するものではない。
全シート比較、URL再オープン比較、サーバー反映確認は行わない。
書式、名前定義、シートのVBAコード、図形の見た目などの完全一致は保証しない。

3-3の既存 `verify()` はローカル生成物のXML検証としてそのまま利用するが、
01／02コピーのZIP内部比較や保存後のVBA比較には流用しない。

## 12. エラー分類

```python
class ExcelVbaError(WorkbookStoreError): ...
class ExcelVbaPreSaveError(ExcelVbaError): ...
class ExcelVbaPublicationUnknown(PublicationOutcomeUnknown): ...
class ExcelVbaVerificationError(ExcelVbaPublicationUnknown): ...
```

| 分類 | 例 | 状態 |
|---|---|---|
| 設定・起動エラー | マクロブックなし、COM起動失敗、必須マクロなし | 変更前。ワーカー・Excelの終了確認後に `ready` |
| 取得エラー | URLを開けない、SaveCopyAs失敗、認証なし | 変更前。ワーカー・Excelの終了確認後に `ready` |
| 3-1/3-2/3-3エラー | 既存処理失敗、競合 | 変更前。`ready`へ復元可能な場合のみ |
| 保存前エラー | 対象シートなし、形式不一致、AutoSave無効化を確認できない | 本処理によるSharePoint変更がないと確認できた場合のみ `ready` |
| 保存成否不明 | `Save` 開始後の例外、タイムアウト、COM切断 | `in_progress` |
| 検証失敗 | 保存後の対象シート検証失敗 | `in_progress` |
| AutoSave復元失敗 | 保存完了後にオンへの復元を確認できない | `in_progress` |
| 状態記録失敗 | 保存・検証済みだが `applied` 保存失敗 | `in_progress`。自動再実行禁止 |

公開成否不明時は、元URL、ローカル結果パス、状態ファイルをGUIに案内する。
`ExcelVbaPublicationUnknown` は既存の `PublicationOutcomeUnknown` としても扱い、
復元や `ready` への状態変更に進まない。Graphへの自動フォールバック、
VBA操作の自動再試行は行わない。

`SaveWorkbookAndVerify` のワーカー異常終了、結果JSON欠落・不正などで
保存開始の有無を判定できない場合も `unknown` とする。ワーカーを起動できないなど、
保存前と確定できる場合のみ保存前エラーとする。

ランナーの例外は `publication_status` と `worker_stopped`、`excel_stopped` を
保持する。02への接続時は、保存前エラーであっても両プロセスの終了が確認できない
場合は `ready` に戻さない。マクロが成功していても終了確認や後処理に失敗した場合は
成功扱いにせず、保存結果と終了確認結果を分けて利用者に通知する。
検証済みのマクロ結果を取得できた場合は例外の `macro_result` にも保持し、
保存結果の詳細と終了確認・後処理の失敗を区別できるようにする。

既存の `mark_ready_after_restore(workbook_restored=True)` はローカル／UNCおよび
Graph方式の復元確認に引き続き使用する。VBA方式では復元済みと偽らず、
本処理によるSharePoint変更がないと確認した場合に限り `in_progress` から
`ready` に戻す状態遷移を `UpdateStateStore` に追加する。これは他利用者による
変更がないことの保証ではない。本処理による変更の有無を確認できない場合や
状態記録に失敗した場合は `ready` とせず、利用者へ通知する。

## 13. Excel実行制御

- `DispatchEx` で新しいExcelプロセスを起動する。
- 通常は非表示とする。
- `excel_visible=true` の場合のみ可視にする。
- 対象ブックを開く際に `AddToMru=False` とし、処理中は `ScreenUpdating=False` を維持する。
- シートコピー・旧シート削除時に `DisplayAlerts=False` とし、終了時に復元する。
- 共有VBAと同じく `Save` 中も `DisplayAlerts=False` を維持し、ブラウザー編集セッション中の
  確認ダイアログ待ちを避ける。保存不能・COM切断・タイムアウトは成否不明として扱う。
- 対象ブックのAutoSaveを差し替え前にオフと確認する。保存完了後のみ元がオンなら戻す。
  差し替え途中の失敗では戻さず通知する。切替・復元による追加影響は未調査。
- ブックを閉じた後にアプリケーション単位の設定を復元し、失敗は通知する。
- リンク更新、読み取り専用通知、修復確認はダイアログを残さない方針とし、未処理の場合はタイムアウトまたはエラーとする。
- 操作対象ブックを開く間はイベントと対象ブックのマクロ実行を無効にし、
  ブックを閉じた後に元の設定へ戻す。復元失敗は通知する。
- 認証はExcelの既存サインイン状態に依存し、Pythonからサインインコードを表示しない。
- `Inspect`、`SaveCopyAsLocal` のタイムアウトは保存前失敗として扱う。
- `SaveWorkbookAndVerify` のタイムアウトは保存前・保存中のどちらかを
  判定できないため、SharePoint保存の成否不明として扱う。
- 専用子プロセス終了後もExcelプロセスを識別できる場合はそのPIDだけを終了し、
  他利用者のExcelは終了しない。識別・終了できない場合は残存プロセスを
  利用者へ通知し、動作を成功扱いにしない。
- 専用ExcelのPIDとプロセスの作成時刻をワーカーから親へ通知し、終了対象の
  同一性を確認する。Excel起動後、ブックを開く前に通知する。PIDの取得・通知前に
  停止した場合も含め、識別または終了を
  確認できなければ手動確認を求める。ワーカーやExcelが動作し続けている可能性が
  ある間は `ready` に戻さず、自動再実行しない。

利用者Excelとは同じプロセスを共有しない。

## 14. GUI

GUIは既存画面を維持する。方式選択ボタンは追加しない。

追加する表示:

- SharePoint設定確認中
- SharePointをExcelで開いています
- SharePoint作業コピーを取得中
- SharePointへ反映・検証中

エラー時は、次を区別して表示する。

- Excelサインイン・URLアクセスの失敗
- マクロブックまたはマクロ不在
- 保存前に停止した失敗
- 保存成否不明
- 保存後のExcel内検証失敗

3-1未完了時は、すべての方式で次の共通文言を表示する。

> 計画結果はまだ完了していません。今回の結果はブックに反映されていません。後から再実行できます。

ローカル／UNCおよびGraph方式では元ブックの復元と `ready` への状態更新が成功した場合、
VBA方式では本処理によるSharePoint変更がないと確認し、`ready` への状態更新が成功した場合に限る。
復元失敗、変更の成否不明、状態更新失敗は共通文言を表示せず、エラーとして通知する。
表示のために復元済みか未変更かを区別する結果情報やGUIの方式別分岐は追加しない。

保存成否不明または検証失敗では、「自動で再実行しない。SharePoint上のブックとローカル結果を手動確認する」と案内する。

## 15. 変更対象ファイル

| ファイル | 変更内容 |
|---|---|
| `common/plan_settings.py` | Excel/VBA関連キーを追加し、設定値を型付きで返す |
| `common/excel_vba_sharepoint.py` | 共通 `ExcelComRunner`、JSON変換、読み取り操作を追加 |
| `common/excel_vba_worker.py` | COM実行を行う専用子プロセスの入力・出力契約を追加 |
| `launchers/launch_update_schedule.py` | exeから同じワーカーを起動する内部モードを追加 |
| `update_schedule/orchestrator.py` | 02二重実行防止とVBA方式の取得・直接更新経路を扱う |
| `update_schedule` のPython比較処理 | 11.1節に従いローカルの01／02コピーのZIP内部を比較する |
| `update_schedule/gui.py` | アダプター選択と全方式共通の未完了時の文言を扱う |
| `update_schedule/run_state.py` | 対象回の二重実行防止と、VBA方式の未変更時の状態復帰を追加する |
| `excel/SharePointOperations.bas` | `Inspect`、`SaveCopyAsLocal`、`SaveWorkbookAndVerify` のソースを実装・管理 |
| `excel/SharePointOperations.xlsm` | `.bas` をインポートした管理用ブックを作成・配布 |
| `config/plan_assist.config.txt` | 設定例を追加 |
| `build_exe.py` | ワーカーと `olefile`、COM関連の依存関係、管理用ブックが配布物で利用できるようにする |
| `update_schedule/README.md` | Excelサインイン、管理用`.xlsm`の作成・更新、URL制限、手動復旧を追記 |

既存の `common/file_operation_sharepoint.py` と
`SharePointWorkbookStore` は削除しない。ただし今回の追加処理から直接利用しない。

## 16. 既存03処理との関係

3-1、3-2、3-3の処理ロジックは変更しない。3-3の変更セル一覧を新たに取得しない。

3-3はローカル作業コピーを入力とし、結果ブックを生成する。保存処理はその
対象シートだけを既存SharePointブックに差し替える。参照付替えは行うが、
CodeName・シートVBAなどへの追加対策や完全保持は保証しない。

## 17. 01_StartScheduleへの後続展開

01は最初に変更しない。共通Excel操作部は01の次の契約を満たすように実装する。
`common/file_source.py` のbackend選択など、01への接続は後続作業で実施する。
その間、01でGraph取得したコピーと02でExcel経由取得したコピーを比較する場合がある。
両方式の取得結果について11節の比較を実環境で検証する。

- SU_Others用URLとSeibanList用URLを独立して処理できる。
- 元ファイル名を返せる。
- `.xlsx` / `.xlsm` を判別できる。
- 指定されたローカルフォルダーと `stem` でコピーを作成できる。
- 操作後に対象Excelブックを閉じる。
- 共有先の元ファイルを書き換えない。

01の受入条件:

1. 2入力とも取得できる。
2. 出力ファイル名が現行01と同じである。
3. 拡張子が元ファイルと同じである。
4. 数値、数式、図形、VBA有無が取得元と一致する。
5. SharePoint元ファイルが変更されない。

## 18. テスト

### 18.0 今回の確認結果

- VBAのコンパイルと、入力不正時の保存前エラーをユーザーが確認した。
- ユーザーから、取得、正常保存、差分通知、参照付替え・失敗時の停止、
  AutoSaveの手動確認が完了したと報告された。
- `.xlsx`／`.xlsm` の未確認形式と、Python経由の実保存・終了確認が完了したと
  ユーザーから報告された。ケース別の詳細結果は記録していない。
- Python単体テストは `update_schedule.test_excel_vba_worker` と
  `update_schedule.test_orchestrator.VbaOrchestratorTests` の38件が成功した。
- VBAプロジェクト付きローカル `.xlsm` で、Prepare → Python COM Copy → Completeの
  分割経路による保存・保存後検証を確認し、対象ファイル更新とworker・専用Excel終了も
  確認した。
- 02とGUIの内部方式選択はFakeランナー等で検証した。02経由の実環境保存、
  実同時編集、デスクトップExcelによる他利用者の編集、AutoSave切替・復元の追加影響、
  サーバー反映と配布は未検証。

### 18.1 Python単体テスト

以下には配布・実環境での後続確認も含む。必要な箇所ではFake Excelランナーを使用する。
既存テストを再利用し、同種の比較ケースはまとめて検証する。

- backend未指定時に`excel_vba`が選ばれること。
- 不正なbackend、設定、マクロパス、タイムアウトを拒否すること。
- JSONの `ok` / `error` / `unknown` を正しい例外へ変換すること。
- ソース実行とexe実行で適切なワーカー起動方法を選び、同じJSON契約を使うこと。
- タイムアウト時に専用子プロセスを終了し、Excelの識別・終了を確認できない場合は
  `ready` に戻さず利用者に通知すること。
- 同一PC・同一対象回では方式が異なっても二重実行を拒否し、終了後は再取得できること。
- 最初のExcelワーカー起動前に `in_progress` を記録し、異常終了後は自動再実行しないこと。
- 保存処理のワーカー異常終了や結果JSON欠落・不正では `in_progress` を維持すること。
- ローカル／SMB/UNCでは `FileSystemWorkbookStore` が選ばれること。
- VBA方式でブックファイル全体のバイト比較が呼ばれないこと。
- `ready` で保存前失敗した場合は再実行可能な状態へ戻ること。
- 保存開始後の失敗・検証失敗では `in_progress` のままであること。
- Graph方式への自動フォールバックが発生しないこと。
- 管理用ブック未配置時にSharePoint更新前で停止すること。
- 既定マクロパスがアプリ配置ディレクトリ配下の `excel` を指すこと。
- 事前確認で更新マクロを呼ばないこと。
- コピー比較の差異は警告、保存後比較の差異は成否不明として扱うこと。
- コピー取得の成功後にPythonで01／02コピーを比較し、比較不能な場合は停止すること。
- ZIP内部ファイルの追加・削除・変更を区別し、名前順で返すこと。
- 対象外シートを含む通常の内部ファイルやVBAストリームの変更を検出すること。
- 指定したXMLの表現差、`modified`、`documentId`、VBAの4項目およびOLE日時だけの
  差異を除外し、`schemaRef` の順序差を無視すること。
- `schemaRef` の追加・削除・重複数、`itemID`、除外対象以外のXML属性、
  OLEストリーム・ストレージの追加・削除やCLSIDの変更を検出すること。
- ZIP破損、同名エントリ重複、XML／OLE不正、VBA必須項目不正、必要な依存関係
  不足は比較不能として停止すること。
- 対象シートの存在を比較関数とは別に両コピーで確認すること。
- 配布物の実行環境で `olefile` を読み込めること。
- VBA方式の未変更時のみ `ready` に戻し、復元済みと扱わないこと。
- 3-1未完了時に、すべての方式で共通文言を表示すること。
- 復元失敗、変更の成否不明、状態更新失敗では未完了の共通文言を表示せず、エラーを通知すること。
- 対象情報取得の `Inspect` が事前確認を兼ね、重複実行しないこと。
- AutoSaveを無効化できない場合はシート差し替え前に停止すること。
- 保存開始後の失敗や成否不明では `in_progress` を維持すること。
- 対象シートの差分通知、結果欠落、復元失敗、終了未確認を区別すること。

### 18.2 VBA単体確認

次はユーザーから報告された確認結果である。ケース別の詳細出力や、各ケースを
両形式で実施したかは記録していない。旧来のVBA内コピーと、今回の分割経路の結果は
区別して扱う。

今回の分割経路では、VBAプロジェクト付きローカル `.xlsm` について管理用ブックへの
反映・コンパイル、Python COMコピー、保存、保存後検証、worker停止、専用Excel停止、SharePoint上での保存を
確認した。

| 項目 | 結果・確認範囲 |
|---|---|
| `.bas` のコンパイル・内容一致 | 新規ブックへのインポートとコンパイルでエラーなし。管理用 `.xlsm` と最新 `.bas` の内容全体の一致をユーザーが確認 |
| `.xlsx`、`.xlsm` の `Inspect` | 確認済み |
| 正常コピー、コピー先拡張子不一致 | 期待どおりと報告 |
| コピー元の読み取り専用・リンク更新なし | `SaveCopyAsLocal` と `OpenBook` のソース指定を確認。実行時の状態を独立に検証した記録はない |
| 管理用ブック自身を保存しないこと | 管理用ブックを結果パスに指定し、保存前エラーとなるケースを確認 |
| 対象シートなし | 保存前エラーを確認 |
| 結果ブック側の対象シートなし | シート名を変更した結果ブックで保存前エラーを確認。構成不一致で先に停止し得る |
| 拡張子・VBA有無の不一致 | コピー先・結果パスの拡張子不一致と、期待情報の `has_vba` 不一致を確認。結果ブックだけのVBA有無が異なる実ファイルでの確認は未記録 |
| 取得時コピーとの差分通知 | 差分なし・差分ありで期待どおりと報告 |
| 参照付替え・失敗時の旧シート | 数式・名前・グラフ・入力規則、失敗時の停止について確認完了と報告 |
| 保存後の対象シート・旧シート不在・AutoSave | 手動確認完了と報告。AutoSave切替・復元の追加影響は未調査 |

追加手順の初回実行ではCOM引数エラーが発生したが、マクロブックを保存して開き直した後、
保存前エラーの5ケースは期待どおりになった。初回エラーの原因は未確定。

AutoSave復元の手動確認には、管理用ブックの
`TestSaveAndEnableAutoSave(sharePointUrl)` を使用できる。検証専用ブックを
書き込み可能で開き、AutoSaveをオフにして明示保存し、オンにして状態を確認して閉じる。
ブック内容を編集する処理は含まない。`ok` はオン状態の確認を意味し、
他利用者への影響や意図しない保存がないことの保証ではない。
保存開始後のエラーは `unknown` とし、自動再実行せず対象と履歴を確認する。
Pythonからは `ExcelComRunner.run_macro("TestSaveAndEnableAutoSave", URL)` で
呼び出せる。テスト用の変更済み `.bas` を管理用 `.xlsm` にインポートしてから、
承認された検証専用URLのみを指定する。

### 18.3 Windows実環境の手動統合テスト

URLを直接開けるかの切り分けには、リポジトリルートで
`python -m update_schedule.sharepoint_open_check` を実行する。
対象URLを対話入力し、専用Excelでマクロ実行を無効にして読み取り専用で開き、
保存せず閉じる。日本語URLをPowerShellのパイプでPythonソースに埋め込まない。

保存実験はユーザーが許可した検証用ファイルのみで行う。初回条件は、他利用者が
ブラウザで編集可能だが未編集であることとし、実同時編集・デスクトップExcelは対象外。
`.xlsx` と `.xlsm` で対象シートの差し替え、参照付替え、AutoSave、
失敗時の通知、専用Excelの終了を確認する。URL再オープン比較やサーバー反映確認は
本方式の検証に含めない。02の状態遷移と配布物の検証は後続作業で行う。

## 19. 運用上の制約

- 共同編集や複数利用者の同時更新を排他する機能はない。
- 対象シートの取得後の変更は差分を通知するが、その内容を統合せず差し替える。
- 対象外シートは置換しないが、参照の付替えやExcelの保存による影響を完全には保証しない。
- Excel/VBA方式はSharePointへ直接保存するため、途中状態が保存される可能性を否定できない。
- Excelの非表示起動でも認証や確認ダイアログがある場合、タイムアウトする可能性がある。導入前に可視モードで確認する。
- `SaveCopyAs`、差し替え、`Save`やExcel内検証が環境依存で失敗した場合は利用できない。
- AutoSaveの切替・復元による追加影響は未調査であり、サーバー反映は保証しない。
- 実ファイルへの導入前に検証用コピーを使用する。

## 20. 実装手順

各手順の確認結果と未解決事項を次の作業へ引き継ぐ。01への接続は初回実装に含めない。

1. **実環境の事前確認**  
   保存が許可された検証用SharePointブックを使用し、ExcelでのURLオープン、
   `SaveCopyAs`、対象シートの差し替えと保存を確認する。実運用のブックは使用しない。
2. **設定・状態管理**  
   Excel/VBA設定、全方式共通の同一対象回の二重実行防止、VBA方式の未変更時の
   状態復帰を追加する。設定値と状態遷移、二重実行・異常終了時の挙動をテストする。
3. **コピー比較**  
   既存試作を通常のアプリコードへ移し、11.1節のZIP/XML/OLE比較を実装する。
   既存テストを再利用し、差分・除外項目・比較不能を確認する。
4. **Excelワーカー**  
   ソース・exe双方の起動経路、JSON受け渡し、タイムアウト、専用Excelの終了確認を
   実装する。起動方式と異常終了時の分類をテストする。
5. **VBAソース**  
   `excel/SharePointOperations.bas` に `Inspect`、`SaveCopyAsLocal`、
   `SaveWorkbookAndVerify` を実装し、ソースとして管理する。
6. **管理用ブック**  
   `.bas` を管理用 `.xlsm` にインポートしてコンパイルし、18.2節の確認を行う。
   ソースと配布するブックの内容を一致させる。
   現状、検証用ブックでのコンパイルと手動確認、および管理用ブックと最新 `.bas` の
   内容全体の一致はユーザーから確認済みと報告された。配布対象としての確認は未完了。
   18.2節の確認範囲が限定される項目の追加確認要否は、用途に応じて判断する。
   手順6では配布・02接続を対象外とした。
7. **02への接続**  
   VBA方式の取得・比較・3-1〜3-3・保存検証とGUI内部の方式選択を接続する。
   保存前失敗と成否不明の状態遷移、ローカルの既存動作をテストする。
   SMB/UNCの実環境動作は確認済み。
8. **GUI・配布・説明**  
   進捗・エラー表示、管理用ブックと依存ライブラリの配布、設定例とREADMEを整備する。
   ソース・exeの起動と配布物の必要ファイルを確認する。
9. **総合検証**  
   関連する自動テストを実行し、18.3節のWindows実環境テストを検証用ブックで実施する。
   未実施や失敗した項目は明記し、解消または運用上の判断を得てから導入する。

