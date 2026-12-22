
'==========================================================
' 製番リスト管理マクロ
'==========================================================
Public Const SH_LIST As String = "製番リスト"
Public Const SH_PLAN As String = "計画対象"
Public Const SH_EXT As String = "データ抽出"
Public Const SH_DEST As String = "搬入先テーブル"
Public Const TPL_PREFIX As String = "工程テンプレート"

' データ抽出シート：A列のラベルで入力セル（B列）を探す
Private Const LBL_MODEL As String = "対象機種"            ' この行の B列以降に機種名
Private Const LBL_TRANSPORT As String = "移送期間"
Private Const LBL_MAXSTARTUP As String = "最大立ち上げ期間"
Private Const LBL_FIRSTPROC As String = "現法第一工程期間"
Private Const DEF_TRANSPORT As Long = 30
Private Const DEF_MAXSTARTUP As Long = 120
Private Const DEF_FIRSTPROC As Long = 14

' ファイルAの列
Private Const A_COL_ID As Long = 6      ' F:製番ID
Private Const A_COL_MODEL As Long = 8   ' H:機種名
Private Const A_COL_DEST As Long = 9    ' I:搬入先
Private Const A_COL_NAME As Long = 10   ' J:装置名称
Private Const A_COL_DUE As Long = 12    ' L:希望納期

' 製番リストの列（計画対象は A=登録日時、B～R は製番リストと同じ）
Public Const C_CHK As Long = 1      ' A:計画対象
Public Const C_ID As Long = 2       ' B:製番ID
Public Const C_NAME As Long = 3     ' C:装置名称
Public Const C_CUST As Long = 4     ' D:顧客名
Public Const C_FAB As Long = 5      ' E:Fab名
Public Const C_AREA As Long = 6     ' F:エリア名
Public Const C_SHIP As Long = 7     ' G:出荷日
Public Const C_ARRIVE As Long = 8   ' H:搬入予定日
Public Const C_DONE As Long = 9     ' I:完了予定日
Public Const C_TPL As Long = 10     ' J:工程選択
Public Const C_LAST As Long = 18    ' R:工程4_終了期限日
' 工程p の開始可能日 = 9 + 2p 列（K,M,O,Q）、終了期限日 = 10 + 2p 列（L,N,P,R）

' 書式
Private Const DEF_HOURS_PER_DAY As Double = 8   ' 日次標準作業時間が未入力のときの値
Private Const DATE_FMT As String = "yyyy/mm/dd"
Private Const DATETIME_FMT As String = "yyyy/mm/dd hh:mm:ss"
Private Const GRAY_COLOR As Long = 14277081   ' RGB(217,217,217)
Private Const PINK_COLOR As Long = 15129855   ' RGB(255,220,230) 薄いピンク
Private Const CHANGE_COLOR As Long = 13431551 ' RGB(255,242,204) 薄い黄色（登録済みでデータが変わった行）
Private Const RED_COLOR As Long = 255         ' RGB(255,0,0)
Private Const MAX_LIST_IN_MSG As Long = 30    ' エラーダイアログに列挙する製番の上限

'----------------------------------------------------------
' ボタン：製番リストの更新
'----------------------------------------------------------
Public Sub 製番リスト更新_Click()
    Dim f As Variant
    f = Application.GetOpenFilename( _
        FileFilter:="Excel ファイル (*.xlsx;*.xlsm;*.xls),*.xlsx;*.xlsm;*.xls", _
        Title:="製番リスト（ファイルA）を選択してください")
    If VarType(f) = vbBoolean Then Exit Sub
    製番リスト更新_実行 CStr(f), True
End Sub

Public Function 製番リスト更新_実行(ByVal pathA As String, Optional ByVal showMsg As Boolean = True) As String
    Dim wsList As Worksheet, wsExt As Worksheet
    Dim models As Object, idsA As Object, existing As Object, dest As Object, added As Object
    Dim transportDays As Double, maxStartupDays As Double
    Dim dataA As Variant, wbA As Workbook
    Dim r As Long, c As Long, lastRow As Long, n As Long, nDel As Long, nAdd As Long, modelRow As Long
    Dim id As String, dueV As Variant, shipD As Date, destKey As String
    Dim missingDest As String, missingCount As Long, delRng As Range, msg As String

    Set wsList = ThisWorkbook.Worksheets(SH_LIST)
    Set wsExt = ThisWorkbook.Worksheets(SH_EXT)

    ' --- 対象機種
    Set models = CreateObject("Scripting.Dictionary")
    modelRow = FindLabelRow(wsExt, LBL_MODEL)
    If modelRow > 0 Then
        For c = 2 To wsExt.Cells(modelRow, wsExt.Columns.Count).End(xlToLeft).Column
            If Trim$(CStr(wsExt.Cells(modelRow, c).Value)) <> "" Then
                models(Trim$(CStr(wsExt.Cells(modelRow, c).Value))) = True
            End If
        Next c
    End If
    If models.Count = 0 Then
        MsgBox "「" & SH_EXT & "」シートの「" & LBL_MODEL & "」の行（B列以降）に機種名を入力してください。", vbExclamation
        Exit Function
    End If

    ' --- 期間パラメータ
    transportDays = GetParam(LBL_TRANSPORT, DEF_TRANSPORT)
    maxStartupDays = GetParam(LBL_MAXSTARTUP, DEF_MAXSTARTUP)

    If StrComp(pathA, ThisWorkbook.FullName, vbTextCompare) = 0 Then
        MsgBox "このファイル自身は選択できません。", vbExclamation
        Exit Function
    End If

    On Error GoTo EH
    Application.ScreenUpdating = False
    Application.EnableEvents = False

    ' --- ファイルA読込（読み取り専用）
    Set wbA = Workbooks.Open(Filename:=pathA, UpdateLinks:=0, ReadOnly:=True)
    With wbA.Worksheets(1)
        lastRow = .Cells(.Rows.Count, A_COL_ID).End(xlUp).Row
        If lastRow < 2 Then lastRow = 2
        dataA = .Range(.Cells(1, 1), .Cells(lastRow, A_COL_DUE)).Value
    End With
    wbA.Close SaveChanges:=False
    Set wbA = Nothing

    ' --- ファイルAの製番一覧（見出し行は除く）
    Set idsA = CreateObject("Scripting.Dictionary")
    For r = 2 To UBound(dataA, 1)
        id = Trim$(CStr(dataA(r, A_COL_ID)))
        If id <> "" Then idsA(id) = True
    Next r
    If idsA.Count = 0 Then
        Err.Raise vbObjectError + 1, , "選択したファイルのF列に製番が見つかりません。"
    End If

    ' --- ファイルAに無い製番を製番リストから削除
    lastRow = LastDataRow(wsList, C_ID)
    For r = 2 To lastRow
        id = Trim$(CStr(wsList.Cells(r, C_ID).Value))
        If id <> "" Then
            If Not idsA.Exists(id) Then
                AddRow delRng, wsList.Rows(r)
                nDel = nDel + 1
            End If
        End If
    Next r
    If Not delRng Is Nothing Then delRng.Delete: Set delRng = Nothing

    ' --- 既存製番
    Set existing = CreateObject("Scripting.Dictionary")
    lastRow = LastDataRow(wsList, C_ID)
    For r = 2 To lastRow
        id = Trim$(CStr(wsList.Cells(r, C_ID).Value))
        If id <> "" Then existing(id) = True
    Next r

    ' --- 搬入先テーブル
    Set dest = LoadDestTable()

    ' --- 追加
    Set added = CreateObject("Scripting.Dictionary")
    n = lastRow
    For r = 2 To UBound(dataA, 1)
        id = Trim$(CStr(dataA(r, A_COL_ID)))
        If id <> "" Then
            If models.Exists(Trim$(CStr(dataA(r, A_COL_MODEL)))) _
               And Not existing.Exists(id) And Not added.Exists(id) Then
                dueV = dataA(r, A_COL_DUE)
                If IsDateLike(dueV) Then
                    shipD = Int(ToDate(dueV))
                    If shipD >= Date Then
                        n = n + 1
                        added(id) = True
                        destKey = Trim$(CStr(dataA(r, A_COL_DEST)))
                        With wsList
                            With .Range(.Cells(n, C_TPL), .Cells(n, C_LAST))
                                .ClearContents
                                .Interior.Pattern = xlNone
                                .Font.ColorIndex = xlAutomatic
                            End With
                            .Cells(n, C_CHK).Value = False
                            .Cells(n, C_ID).NumberFormat = "@"
                            .Cells(n, C_ID).Value = id
                            .Cells(n, C_NAME).Value = dataA(r, A_COL_NAME)
                            If dest.Exists(destKey) Then
                                .Cells(n, C_CUST).Value = dest(destKey)(0)
                                .Cells(n, C_FAB).Value = dest(destKey)(1)
                                .Cells(n, C_AREA).Value = dest(destKey)(2)
                            Else
                                .Range(.Cells(n, C_CUST), .Cells(n, C_AREA)).ClearContents
                                missingCount = missingCount + 1
                                If missingCount <= MAX_LIST_IN_MSG Then
                                    missingDest = missingDest & vbLf & "  " & id & "（搬入先：" & _
                                        IIf(destKey = "", "空欄", destKey) & "）"
                                End If
                            End If
                            .Cells(n, C_SHIP).Value = shipD                                        ' G:出荷日
                            .Cells(n, C_ARRIVE).Value = shipD + transportDays                      ' H:搬入予定日
                            .Cells(n, C_DONE).Value = .Cells(n, C_ARRIVE).Value + maxStartupDays   ' I:完了予定日
                            .Range(.Cells(n, C_SHIP), .Cells(n, C_DONE)).NumberFormat = DATE_FMT
                            .Range(.Cells(n, C_TPL + 1), .Cells(n, C_LAST)).NumberFormat = DATE_FMT
                        End With
                        nAdd = nAdd + 1
                    End If
                End If
            End If
        End If
    Next r

    RefreshTemplateValidation

    Application.EnableEvents = True
    Application.ScreenUpdating = True

    msg = "製番リストを更新しました。" & vbLf & _
          "  追加：" & nAdd & " 件" & vbLf & _
          "  削除：" & nDel & " 件"
    製番リスト更新_実行 = msg
    If showMsg Then MsgBox msg, vbInformation

    ' 搬入先が搬入先テーブルに無い製番はエラーダイアログで通知（行は追加済み、顧客名・Fab名・エリア名は空欄）
    If missingDest <> "" Then
        Dim errMsg As String
        If missingCount > MAX_LIST_IN_MSG Then
            missingDest = missingDest & vbLf & "  …ほか " & (missingCount - MAX_LIST_IN_MSG) & " 件"
        End If
        errMsg = "以下の製番（計 " & missingCount & " 件）の搬入先情報が「" & SH_DEST & "」に登録されていません。" & _
                 missingDest & vbLf & vbLf & _
                 "「" & SH_DEST & "」に登録後、該当行の顧客名・Fab名・エリア名を入力してください。"
        製番リスト更新_実行 = msg & vbLf & "ERROR: " & errMsg
        If showMsg Then MsgBox errMsg, vbCritical, "搬入先テーブル未登録"
    End If
    Exit Function

EH:
    Dim eMsg As String: eMsg = Err.Description
    On Error Resume Next
    If Not wbA Is Nothing Then wbA.Close SaveChanges:=False
    Application.EnableEvents = True
    Application.ScreenUpdating = True
    製番リスト更新_実行 = "ERROR: " & eMsg
    If showMsg Then MsgBox "製番リストの更新中にエラーが発生しました。" & vbLf & eMsg, vbCritical
End Function

'----------------------------------------------------------
' ボタン：新規製番の追加
'----------------------------------------------------------
Public Sub 新規製番追加_Click()
    新規製番追加_実行 True
End Sub

Public Function 新規製番追加_実行(Optional ByVal showMsg As Boolean = True) As String
    ' 計画対象シート：A=登録日時、B～R=製番リストの B～R
    Dim wsList As Worksheet, wsPlan As Worksheet
    Dim listIds As Object, uncheckedIds As Object, planIds As Object, listRows As Object
    Dim r As Long, lastList As Long, lastPlan As Long, n As Long
    Dim nAdd As Long, nDel As Long, nPinkDel As Long, nPink As Long, nChange As Long
    Dim id As String, delRng As Range, msg As String, noProc As String, regTime As Date

    Set wsList = ThisWorkbook.Worksheets(SH_LIST)
    Set wsPlan = ThisWorkbook.Worksheets(SH_PLAN)
    lastList = LastDataRow(wsList, C_ID)

    ' --- (1) チェック済みで工程選択が未入力の行があればエラー終了
    For r = 2 To lastList
        If Trim$(CStr(wsList.Cells(r, C_ID).Value)) <> "" And IsChecked(wsList.Cells(r, C_CHK).Value) Then
            If Trim$(CStr(wsList.Cells(r, C_TPL).Value)) = "" Then noProc = noProc & ", " & r
        End If
    Next r
    If noProc <> "" Then
        msg = "工程が選択されていません（「" & SH_LIST & "」シート " & Mid$(noProc, 3) & " 行目）"
        新規製番追加_実行 = "ERROR: " & msg
        If showMsg Then MsgBox msg, vbCritical
        Exit Function
    End If

    On Error GoTo EH
    Application.ScreenUpdating = False
    Application.EnableEvents = False

    ' --- 製番リストの製番（全件／チェック無し）
    Set listIds = CreateObject("Scripting.Dictionary")
    Set uncheckedIds = CreateObject("Scripting.Dictionary")
    Set listRows = CreateObject("Scripting.Dictionary")     ' 製番 → チェック済みの行番号（最初の行）
    For r = 2 To lastList
        id = Trim$(CStr(wsList.Cells(r, C_ID).Value))
        If id <> "" Then
            listIds(id) = True
            If Not IsChecked(wsList.Cells(r, C_CHK).Value) Then
                uncheckedIds(id) = True
            ElseIf Not listRows.Exists(id) Then
                listRows(id) = r
            End If
        End If
    Next r

    ' --- (2) 薄いピンクの行を削除
    lastPlan = LastDataRow(wsPlan, C_ID)
    For r = 2 To lastPlan
        If Trim$(CStr(wsPlan.Cells(r, C_ID).Value)) <> "" And wsPlan.Cells(r, C_ID).Interior.Color = PINK_COLOR Then
            AddRow delRng, wsPlan.Rows(r)
            nPinkDel = nPinkDel + 1
        End If
    Next r
    If Not delRng Is Nothing Then delRng.Delete: Set delRng = Nothing

    ' --- (3) 既存行をグレーに
    lastPlan = LastDataRow(wsPlan, C_ID)
    If lastPlan >= 2 Then
        wsPlan.Range(wsPlan.Cells(2, 1), wsPlan.Cells(lastPlan, C_LAST)).Interior.Color = GRAY_COLOR
    End If

    ' --- (4) 登録日時
    regTime = Now

    ' --- (5) チェック済みかつ未登録の製番を追加
    Set planIds = CreateObject("Scripting.Dictionary")
    For r = 2 To lastPlan
        id = Trim$(CStr(wsPlan.Cells(r, C_ID).Value))
        If id <> "" Then planIds(id) = True
    Next r
    n = lastPlan
    For r = 2 To lastList
        id = Trim$(CStr(wsList.Cells(r, C_ID).Value))
        If id <> "" And IsChecked(wsList.Cells(r, C_CHK).Value) And Not planIds.Exists(id) Then
            n = n + 1
            planIds(id) = True
            With wsPlan
                .Cells(n, 1).Value = regTime
                .Cells(n, 1).NumberFormat = DATETIME_FMT
                .Cells(n, C_ID).NumberFormat = "@"
                .Range(.Cells(n, C_ID), .Cells(n, C_LAST)).Value = wsList.Range(wsList.Cells(r, C_ID), wsList.Cells(r, C_LAST)).Value
                .Range(.Cells(n, C_SHIP), .Cells(n, C_DONE)).NumberFormat = DATE_FMT
                .Range(.Cells(n, C_TPL + 1), .Cells(n, C_LAST)).NumberFormat = DATE_FMT
                .Range(.Cells(n, 1), .Cells(n, C_LAST)).Interior.Pattern = xlNone
            End With
            nAdd = nAdd + 1
        End If
    Next r

    ' --- (6) 製番リストに無い製番を削除
    lastPlan = LastDataRow(wsPlan, C_ID)
    For r = 2 To lastPlan
        id = Trim$(CStr(wsPlan.Cells(r, C_ID).Value))
        If id <> "" Then
            If Not listIds.Exists(id) Then
                AddRow delRng, wsPlan.Rows(r)
                nDel = nDel + 1
            End If
        End If
    Next r
    If Not delRng Is Nothing Then delRng.Delete: Set delRng = Nothing

    ' --- (7) 登録済みの製番でデータが変わった行は、内容を更新して薄い黄色に
    lastPlan = LastDataRow(wsPlan, C_ID)
    For r = 2 To lastPlan
        id = Trim$(CStr(wsPlan.Cells(r, C_ID).Value))
        If id <> "" Then
            If listRows.Exists(id) And Not uncheckedIds.Exists(id) Then
                If RowDiffers(wsPlan, r, wsList, listRows(id)) Then
                    With wsPlan
                        .Range(.Cells(r, C_ID + 1), .Cells(r, C_LAST)).Value = _
                            wsList.Range(wsList.Cells(listRows(id), C_ID + 1), wsList.Cells(listRows(id), C_LAST)).Value
                        .Range(.Cells(r, C_SHIP), .Cells(r, C_DONE)).NumberFormat = DATE_FMT
                        .Range(.Cells(r, C_TPL + 1), .Cells(r, C_LAST)).NumberFormat = DATE_FMT
                        .Range(.Cells(r, 1), .Cells(r, C_LAST)).Interior.Color = CHANGE_COLOR
                    End With
                    nChange = nChange + 1
                End If
            End If
        End If
    Next r

    ' --- (8) 製番リストでチェックが外れている製番を薄いピンクに
    lastPlan = LastDataRow(wsPlan, C_ID)
    For r = 2 To lastPlan
        id = Trim$(CStr(wsPlan.Cells(r, C_ID).Value))
        If id <> "" Then
            If uncheckedIds.Exists(id) Then
                wsPlan.Range(wsPlan.Cells(r, 1), wsPlan.Cells(r, C_LAST)).Interior.Color = PINK_COLOR
                nPink = nPink + 1
            End If
        End If
    Next r

    Application.EnableEvents = True
    Application.ScreenUpdating = True

    msg = "計画対象を更新しました。" & vbLf & _
          "  追加：" & nAdd & " 件（白背景、登録日時 " & Format$(regTime, DATETIME_FMT) & "）" & vbLf & _
          "  変更：" & nChange & " 件（黄色背景、内容が変わった製番）" & vbLf & _
          "  削除：" & nPinkDel & " 件（前回ピンクの行）" & vbLf & _
          "  削除：" & nDel & " 件（製番リストに無い製番）" & vbLf & _
          "  ピンク表示：" & nPink & " 件（チェックが外れている製番。次回の実行で削除）"
    新規製番追加_実行 = msg
    If showMsg Then MsgBox msg, vbInformation
    Exit Function

EH:
    Dim eMsg As String: eMsg = Err.Description
    On Error Resume Next
    Application.EnableEvents = True
    Application.ScreenUpdating = True
    新規製番追加_実行 = "ERROR: " & eMsg
    If showMsg Then MsgBox "計画対象の更新中にエラーが発生しました。" & vbLf & eMsg, vbCritical
End Function

'----------------------------------------------------------
' 工程日程の計算（製番リストの1行）
'----------------------------------------------------------
Public Sub 工程日程計算(ByVal ws As Worksheet, ByVal r As Long)
    Dim tpl As Worksheet, d As Variant, has As Variant, p As Long
    Dim arriveV As Variant, doneV As Variant, firstProc As Double

    With ws.Range(ws.Cells(r, C_TPL + 1), ws.Cells(r, C_LAST))
        .ClearContents
        .Interior.Pattern = xlNone
        .Font.ColorIndex = xlAutomatic
    End With
    If Not GetTemplate(ws, r, tpl, True) Then Exit Sub

    d = GetProcessDurations(tpl, has)   ' d(1)～d(4)：各工程の工期[日]、has(p)：作業の有無
    firstProc = GetParam(LBL_FIRSTPROC, DEF_FIRSTPROC)

    ws.Range(ws.Cells(r, C_TPL + 1), ws.Cells(r, C_LAST)).NumberFormat = DATE_FMT

    ' 作業が無い工程の 開始可能日・終了期限日 セルをグレーに
    For p = 1 To 4
        If Not has(p) Then
            ws.Range(ws.Cells(r, StartCol(p)), ws.Cells(r, EndCol(p))).Interior.Color = GRAY_COLOR
        End If
    Next p

    ' 開始可能日（前から）
    arriveV = ws.Cells(r, C_ARRIVE).Value
    If IsDateLike(arriveV) Then
        ws.Cells(r, StartCol(1)).Value = ToDate(arriveV)                                  ' K = H
        If has(1) Then
            ws.Cells(r, StartCol(2)).Value = ws.Cells(r, StartCol(1)).Value + d(1)        ' M = K + 工程1
        Else
            ws.Cells(r, StartCol(2)).Value = ToDate(arriveV) + firstProc                  ' M = H + 現法第一工程期間
        End If
        ws.Cells(r, StartCol(3)).Value = ws.Cells(r, StartCol(2)).Value + d(2)            ' O = M + 工程2
        ws.Cells(r, StartCol(4)).Value = ws.Cells(r, StartCol(3)).Value + d(3)            ' Q = O + 工程3
    End If

    ' 終了期限日（後ろから）
    doneV = ws.Cells(r, C_DONE).Value
    If IsDateLike(doneV) Then
        ws.Cells(r, EndCol(4)).Value = ToDate(doneV)                                      ' R = I
        ws.Cells(r, EndCol(3)).Value = ws.Cells(r, EndCol(4)).Value - d(4)                ' P = R - 工程4
        ws.Cells(r, EndCol(2)).Value = ws.Cells(r, EndCol(3)).Value - d(3)                ' N = P - 工程3
        ws.Cells(r, EndCol(1)).Value = ws.Cells(r, EndCol(2)).Value - d(2)                ' L = N - 工程2
    End If
    If Not has(1) And IsDateLike(arriveV) Then
        ws.Cells(r, EndCol(1)).Value = ToDate(arriveV) + firstProc                        ' L = H + 現法第一工程期間
    End If

    ApplyOverrunFont ws, r, d
End Sub

' 開始可能日 + 工期 > 終了期限日 の工程は、開始可能日・終了期限日の文字色を赤に
Public Sub ApplyOverrunFont(ByVal ws As Worksheet, ByVal r As Long, ByVal d As Variant)
    Dim p As Long, s As Variant, e As Variant, rng As Range
    For p = 1 To 4
        Set rng = Union(ws.Cells(r, StartCol(p)), ws.Cells(r, EndCol(p)))
        s = ws.Cells(r, StartCol(p)).Value
        e = ws.Cells(r, EndCol(p)).Value
        If IsDateLike(s) And IsDateLike(e) Then
            If ToDate(s) + d(p) > ToDate(e) Then
                rng.Font.Color = RED_COLOR
            Else
                rng.Font.ColorIndex = xlAutomatic
            End If
        Else
            rng.Font.ColorIndex = xlAutomatic
        End If
    Next p
End Sub

' 日付セル（K～R）を手で修正したときの文字色の再判定
Public Sub 期限超過判定(ByVal ws As Worksheet, ByVal r As Long)
    Dim tpl As Worksheet, has As Variant
    If Not GetTemplate(ws, r, tpl, False) Then
        ws.Range(ws.Cells(r, C_TPL + 1), ws.Cells(r, C_LAST)).Font.ColorIndex = xlAutomatic
        Exit Sub
    End If
    ApplyOverrunFont ws, r, GetProcessDurations(tpl, has)
End Sub

' 全行の工程日程を再計算（テンプレートや期間の設定を変えたときに手動実行）
Public Sub 工程日程_全行再計算()
    Dim ws As Worksheet, r As Long
    Set ws = ThisWorkbook.Worksheets(SH_LIST)
    Application.EnableEvents = False
    Application.ScreenUpdating = False
    For r = 2 To LastDataRow(ws, C_ID)
        If Trim$(CStr(ws.Cells(r, C_ID).Value)) <> "" Then 工程日程計算 ws, r
    Next r
    Application.ScreenUpdating = True
    Application.EnableEvents = True
End Sub

' 各工程(1～4)の工期 = 作業ごとの最小工期（工数 / (最大人数 × 日次標準作業時間) を整数に切り上げ）の最大値
' 作業が無い工程は 0 日、found(p) = False
Public Function GetProcessDurations(ByVal tpl As Worksheet, ByRef found As Variant) As Variant
    Dim res(1 To 4) As Double, f(1 To 4) As Boolean
    Dim cProc As Long, cHours As Long, cMax As Long, cDaily As Long
    Dim r As Long, lastRow As Long, p As Long, h As Variant, m As Variant, dh As Variant
    Dim hpd As Double, dd As Double

    cProc = FindHeaderCol(tpl, "工程番号", 1)
    cHours = FindHeaderCol(tpl, "工数", 4)
    cMax = FindHeaderCol(tpl, "最大人数", 6)
    cDaily = FindHeaderCol(tpl, "日次標準作業時間", 7)

    lastRow = tpl.Cells(tpl.Rows.Count, cProc).End(xlUp).Row
    For r = 2 To lastRow
        If IsNumeric(tpl.Cells(r, cProc).Value) And Trim$(CStr(tpl.Cells(r, cProc).Value)) <> "" Then
            p = CLng(tpl.Cells(r, cProc).Value)
            h = tpl.Cells(r, cHours).Value
            m = tpl.Cells(r, cMax).Value
            dh = tpl.Cells(r, cDaily).Value
            hpd = DEF_HOURS_PER_DAY
            If IsNumeric(dh) And Trim$(CStr(dh)) <> "" Then
                If CDbl(dh) > 0 Then hpd = CDbl(dh)
            End If
            If p >= 1 And p <= 4 And IsNumeric(h) And IsNumeric(m) Then
                If CDbl(m) > 0 And Trim$(CStr(h)) <> "" Then
                    dd = -Int(-(CDbl(h) / (CDbl(m) * hpd)))   ' 切り上げ
                    If Not f(p) Or dd > res(p) Then res(p) = dd
                    f(p) = True
                End If
            End If
        End If
    Next r

    found = f
    GetProcessDurations = res
End Function

'----------------------------------------------------------
' J列（工程選択）のプルダウンを工程テンプレートシート名で更新
'----------------------------------------------------------
Public Sub RefreshTemplateValidation()
    Dim ws As Worksheet, s As Worksheet, lst As String
    For Each s In ThisWorkbook.Worksheets
        If s.Name Like TPL_PREFIX & "*" Then lst = lst & "," & s.Name
    Next s
    If lst = "" Then Exit Sub
    lst = Mid$(lst, 2)

    Set ws = ThisWorkbook.Worksheets(SH_LIST)
    If CurrentListFormula(ws.Cells(2, C_TPL)) = lst Then Exit Sub   ' 変更なし
    With ws.Range(ws.Cells(2, C_TPL), ws.Cells(ws.Rows.Count, C_TPL)).Validation
        .Delete
        .Add Type:=xlValidateList, AlertStyle:=xlValidAlertStop, Formula1:=lst
        .IgnoreBlank = True
        .InCellDropdown = True
        .ErrorMessage = "工程テンプレートのシート名を選択してください。"
    End With
End Sub

'----------------------------------------------------------
' 補助関数
'----------------------------------------------------------
Public Function StartCol(ByVal p As Long) As Long
    StartCol = C_TPL - 1 + 2 * p    ' K,M,O,Q
End Function

Public Function EndCol(ByVal p As Long) As Long
    EndCol = C_TPL + 2 * p          ' L,N,P,R
End Function

' J列のテンプレート名からシートを取得
Private Function GetTemplate(ByVal ws As Worksheet, ByVal r As Long, ByRef tpl As Worksheet, ByVal warn As Boolean) As Boolean
    Dim tplName As String
    tplName = Trim$(CStr(ws.Cells(r, C_TPL).Value))
    If tplName = "" Then Exit Function
    On Error Resume Next
    Set tpl = ThisWorkbook.Worksheets(tplName)
    On Error GoTo 0
    If tpl Is Nothing Then
        If warn Then MsgBox "シート「" & tplName & "」が見つかりません。（" & r & "行目）", vbExclamation
        Exit Function
    End If
    GetTemplate = True
End Function

' データ抽出シートのA列でラベルが一致する行（前方一致、見つからなければ 0）
Private Function FindLabelRow(ByVal ws As Worksheet, ByVal label As String) As Long
    Dim r As Long
    For r = 1 To ws.Cells(ws.Rows.Count, 1).End(xlUp).Row
        If Left$(Trim$(CStr(ws.Cells(r, 1).Value)), Len(label)) = label Then FindLabelRow = r: Exit Function
    Next r
End Function

' データ抽出シートの期間パラメータ（ラベル右隣のセル）。未入力なら既定値を入れて返す
Public Function GetParam(ByVal label As String, ByVal defaultValue As Double) As Double
    Dim ws As Worksheet, r As Long, v As Variant
    Set ws = ThisWorkbook.Worksheets(SH_EXT)
    r = FindLabelRow(ws, label)
    If r = 0 Then GetParam = defaultValue: Exit Function
    v = ws.Cells(r, 2).Value
    If IsNumeric(v) And Trim$(CStr(v)) <> "" Then
        GetParam = CDbl(v)
    Else
        GetParam = defaultValue
        ws.Cells(r, 2).Value = defaultValue
    End If
End Function

Private Function LoadDestTable() As Object
    ' 搬入先[A] → Array(顧客名[B], Fab名[C], Area名[F])　※Area列は見出し「Area」で検索
    Dim d As Object, ws As Worksheet, r As Long, k As String, cArea As Long
    Set d = CreateObject("Scripting.Dictionary")
    Set ws = ThisWorkbook.Worksheets(SH_DEST)
    cArea = FindHeaderCol(ws, "Area", 6)
    For r = 2 To ws.Cells(ws.Rows.Count, 1).End(xlUp).Row
        k = Trim$(CStr(ws.Cells(r, 1).Value))
        If k <> "" And Not d.Exists(k) Then
            d(k) = Array(ws.Cells(r, 2).Value, ws.Cells(r, 3).Value, ws.Cells(r, cArea).Value)
        End If
    Next r
    Set LoadDestTable = d
End Function

' 指定列の最終データ行（見出しのみなら1）
Public Function LastDataRow(ByVal ws As Worksheet, ByVal col As Long) As Long
    LastDataRow = ws.Cells(ws.Rows.Count, col).End(xlUp).Row
    If LastDataRow < 1 Then LastDataRow = 1
End Function

Private Function FindHeaderCol(ByVal ws As Worksheet, ByVal header As String, ByVal defaultCol As Long) As Long
    Dim c As Long, lastCol As Long
    lastCol = ws.Cells(1, ws.Columns.Count).End(xlToLeft).Column
    For c = 1 To lastCol
        If Trim$(CStr(ws.Cells(1, c).Value)) = header Then FindHeaderCol = c: Exit Function
    Next c
    FindHeaderCol = defaultCol
End Function

' 計画対象の行と製番リストの行で、C～R列のどこかが違えば True
Private Function RowDiffers(ByVal wsPlan As Worksheet, ByVal planRow As Long, _
                            ByVal wsList As Worksheet, ByVal listRow As Long) As Boolean
    Dim c As Long
    For c = C_ID + 1 To C_LAST
        If Not SameValue(wsPlan.Cells(planRow, c).Value, wsList.Cells(listRow, c).Value) Then
            RowDiffers = True
            Exit Function
        End If
    Next c
End Function

' 日付は同じ日なら一致（表示形式やシリアル値の違いは無視）、それ以外は前後の空白を除いた文字で比較
Private Function SameValue(ByVal a As Variant, ByVal b As Variant) As Boolean
    If IsDateLike(a) And IsDateLike(b) Then
        SameValue = (Int(CDbl(ToDate(a))) = Int(CDbl(ToDate(b))))
    Else
        SameValue = (Trim$(CStr(a)) = Trim$(CStr(b)))
    End If
End Function

Private Sub AddRow(ByRef acc As Range, ByVal rw As Range)
    If acc Is Nothing Then
        Set acc = rw
    Else
        Set acc = Union(acc, rw)
    End If
End Sub

Private Function CurrentListFormula(ByVal c As Range) As String
    On Error Resume Next
    CurrentListFormula = c.Validation.Formula1
End Function

Private Function IsChecked(ByVal v As Variant) As Boolean
    If VarType(v) = vbBoolean Then
        IsChecked = v
    ElseIf IsNumeric(v) And Trim$(CStr(v)) <> "" Then
        IsChecked = (CDbl(v) <> 0)
    Else
        IsChecked = (UCase$(Trim$(CStr(v))) = "TRUE")
    End If
End Function

' 日付またはシリアル値（数値）なら True
Private Function IsDateLike(ByVal v As Variant) As Boolean
    If IsEmpty(v) Or IsError(v) Then Exit Function
    If VarType(v) = vbDate Then
        IsDateLike = True
    ElseIf IsNumeric(v) And Trim$(CStr(v)) <> "" Then
        IsDateLike = (CDbl(v) > 0 And CDbl(v) < 2958466)
    Else
        IsDateLike = IsDate(v)
    End If
End Function

Private Function ToDate(ByVal v As Variant) As Date
    If IsNumeric(v) And VarType(v) <> vbDate Then
        ToDate = CDate(CDbl(v))
    Else
        ToDate = CDate(v)
    End If
End Function


