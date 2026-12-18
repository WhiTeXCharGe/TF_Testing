■ plan_assist フォルダーの置き場所
はい、Program Files の下では正しく動きません。
plan_assist は自分のフォルダーの中に、Work（週ごとのフォルダー・結果・ログ）などを作成・更新します。
Program Files の下は通常のユーザー権限では書き込めないため、作成に失敗します。
ドキュメントの下や C:\plan_assist など、書き込みできる場所にフォルダーごと置いてください。

■ diff_SU_Others.xlsx
現在の仕様では出力されません。変更箇所は比較マクロで確認してください。
1. 反映結果（共有の SU_Others、または Work\日付\output\result_SU_Others）を開き、
   plan_assist\Macro\CompareSuOthers.bas を取り込んで CreateCompareButton を一度実行します。
2. 作られたボタンから、変更前の Work\日付\input\01_SU_Others を選びます。
3. 「比較_変更前」「比較_変更後」「比較_一覧」の3シートが追加され、変わった箇所は赤枠で表示されます。
詳しくは操作マニュアルの10～13ページをご覧ください。

なお、"diff_SU_Others.xlsx" は初期の運用想定に記載していたもので、比較マクロに置き換えたため、出力は実装していません
