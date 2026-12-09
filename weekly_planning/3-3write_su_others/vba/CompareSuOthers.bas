Attribute VB_Name = "CompareSuOthers"
Option Explicit

' =====================================================================================================
' CompareSuOthers  -  compare a NEW SU_Others (the result of 02_UpdateSchedule, or the copy it took before writing) with the OLD one (input\01_SU_Others)
'
' The texts on screen (sheets, button, messages) are Japanese: see JpText below. Keep this file ASCII with CR LF line ends.
'
' Install : Alt+F11 -> File -> Import File -> this .bas   (remove an older "CompareSuOthers" module first)
'           then run CreateCompareButton once (Alt+F8): it makes the compare sheet with a button.
' Use     : open the NEW file, click the button, choose the OLD SU_Others (Work\<date>\input\01_SU_Others).
'           The task sheet of THIS workbook is the NEW version, the file you choose is the OLD version.
'
' Three sheets are added to THIS workbook (the old file is only read; nothing existing is changed):
'   before sheet     the old task sheet. Every bar that is going to change has a red frame.
'   after sheet      the new task sheet. Every added or changed bar has a red frame.
'                    Both sheets have a new first column (changed): a circle on every worker row that has a change
'                    (and the filter arrow is on, so you can show only the rows that changed).
'   list sheet       a list, one row per bar:  Category (Add / Change / Delete), Seiban, Worker, When,
'                    Before, After, Text before, Text after.
'                      Add     = a bar that is new in the new version        (When = After)
'                      Change  = a bar that moved / got longer / was renamed (Before and After)
'                      Delete  = a bar that is gone in the new version       (When = Before)
'
' The old sheet is NOT copied across workbooks (that was heavy and failed on the first click): both views are built
' from a copy of the NEW sheet inside this workbook, and only the changed cells are taken over from the old file.
' If anything fails, the message names the step, and the half-built Compare_* sheets are deleted again.
'
' (ASCII only on purpose: Japanese names are built with ChrW so the file imports correctly on any Windows code page.)
' =====================================================================================================

Private Const SEP As String = "|"

' indexes of the Variant array that LoadSheet returns
Private Const I_VALUES As Long = 0
Private Const I_DATEROW As Long = 1
Private Const I_FIRSTROW As Long = 2
Private Const I_LASTROW As Long = 3
Private Const I_LASTCOL As Long = 4
Private Const I_NAMECOL As Long = 5
Private Const I_COMPCOL As Long = 6
Private Const I_ROWKEY As Long = 7
Private Const I_DATECOL As Long = 8

' ---------------------------------------------------------------------------------- Japanese text
' Every text the user sees is Japanese. JpText turns "~XXXX" into the character with that code (the rest stays as it is),
' so this file can stay ASCII. The comment next to a text says what it means.
Private Function JpText(ByVal s As String) As String
    Dim parts() As String, i As Long, res As String
    parts = Split(s, "~")
    res = parts(0)
    For i = 1 To UBound(parts)
        res = res & ChrW(CLng("&H" & Left$(parts(i), 4))) & Mid$(parts(i), 5)
    Next i
    JpText = res
End Function

Private Function SHEET_BTN() As String          ' "compare" (the sheet with the button)
    SHEET_BTN = JpText("~6BD4~8F03")
End Function

Private Function SHEET_OLD() As String          ' "compare_before"
    SHEET_OLD = JpText("~6BD4~8F03_~5909~66F4~524D")
End Function

Private Function SHEET_NEW() As String          ' "compare_after"
    SHEET_NEW = JpText("~6BD4~8F03_~5909~66F4~5F8C")
End Function

Private Function SHEET_SUM() As String          ' "compare_list"
    SHEET_SUM = JpText("~6BD4~8F03_~4E00~89A7")
End Function

' ---------------------------------------------------------------------------------- names
Private Function TaskSheetName() As String
    ' the task sheet of SU_Others: ChrW(4E88) ChrW(5B9A) ChrW(8868) & "_2026"
    TaskSheetName = ChrW(&H4E88) & ChrW(&H5B9A) & ChrW(&H8868) & "_2026"
End Function

Private Function MarkSymbol() As String
    MarkSymbol = ChrW(&H25CB)        ' a circle
End Function

' ---------------------------------------------------------------------------------- button
Public Sub CreateCompareButton()
    Dim ws As Worksheet, b As Object
    On Error Resume Next
    Set ws = ThisWorkbook.Worksheets(SHEET_BTN)
    On Error GoTo 0
    If ws Is Nothing Then
        Set ws = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count))
        ws.Name = SHEET_BTN
    End If
    For Each b In ws.Buttons
        b.Delete
    Next b
    Set b = ws.Buttons.Add(ws.Range("B2").Left, ws.Range("B2").Top, 240, 36)
    b.Caption = JpText("~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~3068~6BD4~8F03")                ' Compare with the old file
    b.OnAction = "'" & ThisWorkbook.Name & "'!CompareWithOldVersion"
    ' 1. Click the button.
    ws.Range("B5").Value = JpText("~FF11~FF0E~4E0A~306E~30DC~30BF~30F3~3092~62BC~3057~307E~3059~3002")
    ' 2. Choose the old file (input\01_SU_Others).
    ws.Range("B6").Value = JpText("~FF12~FF0E~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~FF08Work ~30D5~30A9~30EB~30C0~5185~306E ~65E5~4ED8 ~2192 input ~306B~3042~308B 01_SU_Others~FF09~3092~9078~3073~307E~3059~3002")
    ' 3. Three sheets are added.
    ws.Range("B7").Value = JpText("~FF13~FF0E~3053~306E~30D5~30A1~30A4~30EB~306B~300C~6BD4~8F03_~5909~66F4~524D~300D~300C~6BD4~8F03_~5909~66F4~5F8C~300D~300C~6BD4~8F03_~4E00~89A7~300D~306E3~3064~306E~30B7~30FC~30C8~304C~8FFD~52A0~3055~308C~307E~3059~3002")
    ' Red frame = changed bar, circle = changed row.
    ws.Range("B8").Value = JpText("~8D64~67A0~306F~5909~308F~3063~305F~4E88~5B9A~3001~300C~5909~66F4~300D~306E~5217~306E~25CB~306F~5909~308F~3063~305F~4F5C~696D~8005~306E~884C~3067~3059~3002")
    ' This workbook is the NEW version.
    ws.Range("B9").Value = JpText("~4ECA~958B~3044~3066~3044~308B~3053~306E~30D5~30A1~30A4~30EB~304C~300C~5909~66F4~5F8C~300D~306B~306A~308A~307E~3059~3002")
End Sub

' ---------------------------------------------------------------------------------- main
Public Sub CompareWithOldVersion()
    Dim oldPath As Variant
    Dim wbOld As Workbook
    Dim secOld As Long
    Dim stepName As String
    Dim oInfo As Variant, nInfo As Variant, oVals As Variant, nVals As Variant
    Dim oRowKey As Object, nRowKey As Object, oDateCol As Object, nDateCol As Object
    Dim wsOldSrc As Worksheet, wsNewSrc As Worksheet, wsOldView As Worksheet, wsNewView As Worksheet, wsSum As Worksheet
    Dim chg() As String
    Dim dRowO() As Long, dColO() As Long, dRowN() As Long, dColN() As Long
    Dim cap As Long, nDiff As Long, nFrames As Long, nMissing As Long, i As Long
    Dim key As Variant, dt As Variant
    Dim rO As Long, rN As Long, cO As Long, cN As Long, txtOld As String, txtNew As String
    Dim counts(1 To 3) As Long, nSummary As Long

    ' dialog title: Select the file BEFORE the change (01_SU_Others in the input folder)
    oldPath = Application.GetOpenFilename(JpText("Excel ~30D5~30A1~30A4~30EB") & " (*.xlsm;*.xlsx),*.xlsm;*.xlsx", , _
                                          JpText("~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~3092~9078~3093~3067~304F~3060~3055~3044~FF08input ~30D5~30A9~30EB~30C0~306E 01_SU_Others~FF09"))
    If VarType(oldPath) = vbBoolean Then Exit Sub
    If LCase$(CStr(oldPath)) = LCase$(ThisWorkbook.FullName) Then
        ' Choose the old file, not this one.
        MsgBox JpText("~3053~306E~30D5~30A1~30A4~30EB~3067~306F~306A~304F~3001~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~3092~9078~3093~3067~304F~3060~3055~3044~3002"), vbExclamation
        Exit Sub
    End If

    secOld = Application.AutomationSecurity
    stepName = JpText("~6E96~5099")      ' preparing
    On Error GoTo Fail
    Application.ScreenUpdating = False
    Application.EnableEvents = False
    Application.DisplayAlerts = False

    stepName = JpText("~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~3092~958B~304F")      ' opening the old file (read only, macros off)
    Application.AutomationSecurity = 3                  ' msoAutomationSecurityForceDisable: do not run the macros of the old file
    Set wbOld = Workbooks.Open(Filename:=CStr(oldPath), UpdateLinks:=0, ReadOnly:=True)
    Application.AutomationSecurity = secOld

    stepName = JpText("~4E88~5B9A~8868~30B7~30FC~30C8~306E~8AAD~307F~8FBC~307F")      ' reading the task sheets
    Set wsOldSrc = wbOld.Worksheets(TaskSheetName())
    Set wsNewSrc = ThisWorkbook.Worksheets(TaskSheetName())
    oInfo = LoadSheet(wsOldSrc)
    nInfo = LoadSheet(wsNewSrc)
    oVals = oInfo(I_VALUES)
    nVals = nInfo(I_VALUES)
    Set oRowKey = oInfo(I_ROWKEY)
    Set nRowKey = nInfo(I_ROWKEY)
    Set oDateCol = oInfo(I_DATECOL)
    Set nDateCol = nInfo(I_DATECOL)

    stepName = JpText("~5909~66F4~3055~308C~305F~30BB~30EB~306E~78BA~8A8D")      ' finding the changed cells
    ' rows are matched by company|name, columns by date. chg(row, col) (coordinates of the NEW sheet) = "old text" & Chr(1) & "new text"
    ReDim chg(1 To nInfo(I_LASTROW), 1 To nInfo(I_LASTCOL))
    cap = 1024
    ReDim dRowO(1 To cap)
    ReDim dColO(1 To cap)
    ReDim dRowN(1 To cap)
    ReDim dColN(1 To cap)
    For Each key In nRowKey.Keys
        If oRowKey.Exists(key) Then
            rN = nRowKey(key)
            rO = oRowKey(key)
            For Each dt In nDateCol.Keys
                If oDateCol.Exists(dt) Then
                    cN = nDateCol(dt)
                    cO = oDateCol(dt)
                    txtOld = CellText(oVals(rO, cO))
                    txtNew = CellText(nVals(rN, cN))
                    If StrComp(txtOld, txtNew, vbBinaryCompare) <> 0 Then
                        nDiff = nDiff + 1
                        If nDiff > cap Then
                            cap = cap * 2
                            ReDim Preserve dRowO(1 To cap)
                            ReDim Preserve dColO(1 To cap)
                            ReDim Preserve dRowN(1 To cap)
                            ReDim Preserve dColN(1 To cap)
                        End If
                        dRowO(nDiff) = rO: dColO(nDiff) = cO: dRowN(nDiff) = rN: dColN(nDiff) = cN
                        chg(rN, cN) = txtOld & Chr(1) & txtNew
                    End If
                End If
            Next dt
        Else
            nMissing = nMissing + 1
        End If
    Next key

    stepName = JpText("~6BD4~8F03_~5909~66F4~5F8C~30B7~30FC~30C8~306E~4F5C~6210")      ' building Compare_New (a copy of the new sheet in this workbook)
    DeleteCompareSheets
    wsNewSrc.Copy After:=ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count)
    Set wsNewView = ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count)
    wsNewView.Name = SHEET_NEW
    RemoveControls wsNewView

    stepName = JpText("~6BD4~8F03_~5909~66F4~524D~30B7~30FC~30C8~306E~4F5C~6210")      ' building Compare_Old (the same sheet, with the old cells put back)
    wsNewSrc.Copy After:=ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count)
    Set wsOldView = ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count)
    wsOldView.Name = SHEET_OLD
    RemoveControls wsOldView
    For i = 1 To nDiff                                  ' only the changed cells come from the old file (value + format)
        wsOldSrc.Cells(dRowO(i), dColO(i)).Copy Destination:=wsOldView.Cells(dRowN(i), dColN(i))
    Next i
    Application.CutCopyMode = False

    stepName = JpText("~8D64~67A0~306E~4F5C~6210")      ' drawing the red frames
    nFrames = OutlineRuns(wsOldView, nInfo, chg)
    nFrames = nFrames + OutlineRuns(wsNewView, nInfo, chg)

    stepName = JpText("~300C~5909~66F4~300D~5217~306E~8FFD~52A0")      ' adding the Changed column
    MarkChangedRows wsOldView, nInfo, chg
    MarkChangedRows wsNewView, nInfo, chg

    stepName = JpText("~6BD4~8F03_~4E00~89A7~30B7~30FC~30C8~306E~4F5C~6210")      ' building Compare_Summary
    Set wsSum = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Sheets(ThisWorkbook.Sheets.Count))
    wsSum.Name = SHEET_SUM
    nSummary = WriteSummary(wsSum, oInfo, nInfo, chg, counts)

    stepName = JpText("~5909~66F4~524D~306E~30D5~30A1~30A4~30EB~3092~9589~3058~308B")      ' closing the old file
    wbOld.Close SaveChanges:=False
    Set wbOld = Nothing

    Application.DisplayAlerts = True
    Application.EnableEvents = True
    Application.ScreenUpdating = True
    On Error Resume Next
    ThisWorkbook.Activate
    wsSum.Activate
    wsSum.Range("A2").Select
    ActiveWindow.FreezePanes = True
    On Error GoTo 0
    ' Add: n  Change: n  Delete: n / (changed cells, red frames) / workers only in the new file / see the list sheet
    Dim doneText As String
    doneText = JpText("~8FFD~52A0: ") & counts(1) & JpText("~3000~3000~5909~66F4: ") & counts(2) & JpText("~3000~3000~524A~9664: ") & counts(3) & vbCrLf & _
               JpText("~FF08~5909~308F~3063~305F~30BB~30EB: ") & nDiff & JpText("~3001~8D64~67A0: ") & nFrames & JpText("~FF09")
    If nMissing > 0 Then doneText = doneText & vbCrLf & JpText("~5909~66F4~5F8C~306B~3060~3051~3042~308B~4F5C~696D~8005~FF08~6BD4~8F03~3057~3066~3044~307E~305B~3093~FF09: ") & nMissing
    doneText = doneText & vbCrLf & JpText("~4E00~89A7~306F~30B7~30FC~30C8~300C~6BD4~8F03_~4E00~89A7~300D~3092~898B~3066~304F~3060~3055~3044~3002")
    MsgBox doneText, vbInformation, JpText("~6BD4~8F03~304C~7D42~308F~308A~307E~3057~305F")
    Exit Sub

Fail:
    Dim msg As String
    ' The comparison failed. Step: ... / Error n: ...
    msg = JpText("~6BD4~8F03~3067~304D~307E~305B~3093~3067~3057~305F~3002") & vbCrLf & JpText("~51E6~7406: ") & stepName & vbCrLf & _
          JpText("~30A8~30E9~30FC ") & Err.Number & ": " & Err.Description
    On Error Resume Next
    Application.CutCopyMode = False
    If Not wbOld Is Nothing Then wbOld.Close SaveChanges:=False
    Application.AutomationSecurity = secOld
    DeleteCompareSheets                                 ' do not leave half-built copies behind
    Application.DisplayAlerts = True
    Application.EnableEvents = True
    Application.ScreenUpdating = True
    MsgBox msg, vbCritical
End Sub

' ---------------------------------------------------------------------------------- reading a task sheet
' returns Array(Values, DateRow, FirstRow, LastRow, LastCol, NameCol, CompCol, RowKey, DateCol)
Private Function LoadSheet(ws As Worksheet) As Variant
    Dim vals As Variant, rowKey As Object, dateCol As Object
    Dim dateRow As Long, firstRow As Long, lastRow As Long, lastCol As Long, nameCol As Long, compCol As Long
    Dim r As Long, c As Long, n As Long, i As Long
    Dim wName As String, wComp As String, k As String

    ' date header row: the first of rows 1..6 that has at least 20 dates in columns 10..60
    dateRow = 0
    For r = 1 To 6
        n = 0
        For c = 10 To 60
            If IsDate(ws.Cells(r, c).Value) Then n = n + 1
        Next c
        If n >= 20 Then
            dateRow = r
            Exit For
        End If
    Next r
    If dateRow = 0 Then Err.Raise vbObjectError + 1, , JpText("~65E5~4ED8~306E~884C~304C~898B~3064~304B~308A~307E~305B~3093: ") & ws.Parent.Name

    nameCol = 3
    compCol = 1
    For c = 1 To 14
        Select Case CellText(ws.Cells(dateRow + 1, c).Value)
            Case ChrW(&H59D3) & ChrW(&H540D)                       ' name header
                nameCol = c
            Case ChrW(&H4F01) & ChrW(&H696D) & ChrW(&H540D)        ' company header
                compCol = c
        End Select
    Next c

    lastCol = ws.Cells(dateRow, ws.Columns.Count).End(xlToLeft).Column
    firstRow = dateRow + 2
    lastRow = ws.Cells(ws.Rows.Count, nameCol).End(xlUp).Row
    If lastRow < firstRow Then Err.Raise vbObjectError + 2, , JpText("~4F5C~696D~8005~306E~884C~304C~898B~3064~304B~308A~307E~305B~3093: ") & ws.Parent.Name

    vals = ws.Range(ws.Cells(1, 1), ws.Cells(lastRow, lastCol)).Value

    Set dateCol = CreateObject("Scripting.Dictionary")
    For c = 1 To lastCol
        If IsDate(vals(dateRow, c)) Then
            k = CStr(CLng(CDate(vals(dateRow, c))))
            If Not dateCol.Exists(k) Then dateCol.Add k, c
        End If
    Next c

    Set rowKey = CreateObject("Scripting.Dictionary")
    For r = firstRow To lastRow
        wName = CellText(vals(r, nameCol))
        wComp = CellText(vals(r, compCol))
        If Len(wName) > 0 And Len(wComp) > 0 Then
            k = wComp & SEP & wName
            i = 1
            Do While rowKey.Exists(k)
                i = i + 1
                k = wComp & SEP & wName & "#" & i
            Loop
            rowKey.Add k, r
        End If
    Next r
    LoadSheet = Array(vals, dateRow, firstRow, lastRow, lastCol, nameCol, compCol, rowKey, dateCol)
End Function

Private Function CellText(ByVal v As Variant) As String
    If IsError(v) Then Exit Function
    If IsEmpty(v) Then Exit Function
    CellText = Trim$(CStr(v))
End Function

' ---------------------------------------------------------------------------------- the sheets
Private Sub DeleteCompareSheets()
    Dim nm As Variant, ws As Worksheet
    For Each nm In Array(SHEET_OLD, SHEET_NEW, SHEET_SUM)
        Set ws = Nothing
        On Error Resume Next
        Set ws = ThisWorkbook.Worksheets(CStr(nm))
        On Error GoTo 0
        If Not ws Is Nothing Then
            Application.DisplayAlerts = False
            ws.Delete
        End If
    Next nm
End Sub

Private Sub RemoveControls(ws As Worksheet)
    ' the copies are views: remove buttons / form controls so they do not run macros
    Dim i As Long
    On Error Resume Next
    For i = ws.Shapes.Count To 1 Step -1
        If ws.Shapes(i).Type = 8 Then ws.Shapes(i).Delete          ' 8 = msoFormControl
    Next i
End Sub

' red frame around every run of changed cells in a row (a run = neighbouring columns with the same old and new text)
Private Function OutlineRuns(ws As Worksheet, info As Variant, chg() As String) As Long
    Dim r As Long, c As Long, c2 As Long, n As Long, lastCol As Long
    lastCol = info(I_LASTCOL)
    For r = info(I_FIRSTROW) To info(I_LASTROW)
        c = 1
        Do While c <= lastCol
            If Len(chg(r, c)) > 0 Then
                c2 = c
                Do While c2 < lastCol
                    If chg(r, c2 + 1) = chg(r, c) Then
                        c2 = c2 + 1
                    Else
                        Exit Do
                    End If
                Loop
                ws.Range(ws.Cells(r, c), ws.Cells(r, c2)).BorderAround LineStyle:=xlContinuous, Weight:=xlMedium, Color:=RGB(255, 0, 0)
                n = n + 1
                c = c2 + 1
            Else
                c = c + 1
            End If
        Loop
    Next r
    OutlineRuns = n
End Function

' a new first column (changed): a circle on every worker row that has a changed cell, with the filter on the header row
Private Sub MarkChangedRows(ws As Worksheet, info As Variant, chg() As String)
    Dim r As Long, c As Long, lastCol As Long, lastRow As Long, labelRow As Long
    Dim hasChg() As Boolean
    lastCol = info(I_LASTCOL)
    lastRow = info(I_LASTROW)
    labelRow = info(I_DATEROW) + 1
    ReDim hasChg(1 To lastRow)
    For r = info(I_FIRSTROW) To lastRow
        For c = 1 To lastCol
            If Len(chg(r, c)) > 0 Then
                hasChg(r) = True
                Exit For
            End If
        Next c
    Next r

    ws.AutoFilterMode = False
    ws.Columns(1).Insert Shift:=xlToRight
    ws.Columns(1).ColumnWidth = 9
    ws.Columns(1).HorizontalAlignment = xlCenter
    ws.Cells(labelRow, 1).Value = JpText("~5909~66F4")      ' Changed
    ws.Cells(labelRow, 1).Font.Bold = True
    For r = info(I_FIRSTROW) To lastRow
        If hasChg(r) Then
            ws.Cells(r, 1).Value = MarkSymbol()
            ws.Cells(r, 1).Font.Color = RGB(255, 0, 0)
        End If
    Next r
    ws.Range(ws.Cells(labelRow, 1), ws.Cells(lastRow, lastCol + 1)).AutoFilter
End Sub

' ---------------------------------------------------------------------------------- summary
' "label" of a cell text: the seiban (module code), "FI/FO" for a mark, otherwise "(other) text"
Private Function LabelOf(ByVal t As String, re As Object, cache As Object) As String
    Dim s As String, m As Object, res As String
    If cache.Exists(t) Then
        LabelOf = cache(t)
        Exit Function
    End If
    s = t
    On Error Resume Next
    s = StrConv(t, vbNarrow)          ' full-width -> half-width (Japanese locale)
    On Error GoTo 0
    s = UCase$(Trim$(s))
    If s = "FI" Or s = "FO" Then
        res = "FI/FO"
    Else
        Set m = re.Execute(s)
        If m.Count > 0 Then
            res = m(0).Value
        Else
            res = JpText("~FF08~305D~306E~4ED6~FF09") & Left$(t, 30)      ' (other)
        End If
    End If
    cache.Add t, res
    LabelOf = res
End Function

' every run (neighbouring date columns, same text) of every worker, grouped by worker|label:  runs(pairKey)(runString) = True
' runString = "SSSSSS|EEEEEE|text" (start / end date serial, 6 digits, so the strings sort by date)
Private Sub CollectRuns(info As Variant, re As Object, cache As Object, runs As Object, pairWorker As Object, pairLabel As Object)
    Dim vals As Variant, rowKey As Object, dateCol As Object
    Dim colDate() As Long, key As Variant, dt As Variant
    Dim r As Long, c As Long, lastCol As Long, t As String, curText As String, curStart As Long, curEnd As Long, lastC As Long

    vals = info(I_VALUES)
    Set rowKey = info(I_ROWKEY)
    Set dateCol = info(I_DATECOL)
    lastCol = info(I_LASTCOL)
    ReDim colDate(1 To lastCol)
    For Each dt In dateCol.Keys
        colDate(dateCol(dt)) = CLng(dt)
    Next dt

    For Each key In rowKey.Keys
        r = rowKey(key)
        curText = ""
        lastC = 0
        For c = 1 To lastCol
            If colDate(c) > 0 Then
                t = CellText(vals(r, c))
                If Len(t) > 0 And t = curText And c = lastC + 1 Then
                    curEnd = colDate(c)
                Else
                    If Len(curText) > 0 Then AddRun runs, pairWorker, pairLabel, CStr(key), curText, curStart, curEnd, re, cache
                    If Len(t) > 0 Then
                        curText = t
                        curStart = colDate(c)
                        curEnd = colDate(c)
                    Else
                        curText = ""
                    End If
                End If
                lastC = c
            End If
        Next c
        If Len(curText) > 0 Then AddRun runs, pairWorker, pairLabel, CStr(key), curText, curStart, curEnd, re, cache
    Next key
End Sub

Private Sub AddRun(runs As Object, pairWorker As Object, pairLabel As Object, ByVal rowKey As String, ByVal txt As String, _
                   ByVal startSerial As Long, ByVal endSerial As Long, re As Object, cache As Object)
    Dim lbl As String, pk As String, rs As String
    lbl = LabelOf(txt, re, cache)
    pk = rowKey & Chr(2) & lbl
    rs = Format$(startSerial, "000000") & SEP & Format$(endSerial, "000000") & SEP & txt
    If Not runs.Exists(pk) Then runs.Add pk, CreateObject("Scripting.Dictionary")
    If Not pairWorker.Exists(pk) Then
        pairWorker.Add pk, Mid$(rowKey, InStr(rowKey, SEP) + 1)
        pairLabel.Add pk, lbl
    End If
    runs(pk)(rs) = True
End Sub

' runs of runList that are not in other (same start, end and text), sorted by date; returns how many
Private Function MissingRuns(runList As Object, other As Object, arr() As String) As Long
    Dim rs As Variant, n As Long, i As Long, j As Long, tmp As String
    If runList Is Nothing Then Exit Function
    For Each rs In runList.Keys
        If other Is Nothing Then
            n = n + 1
            ReDim Preserve arr(1 To n)
            arr(n) = CStr(rs)
        ElseIf Not other.Exists(rs) Then
            n = n + 1
            ReDim Preserve arr(1 To n)
            arr(n) = CStr(rs)
        End If
    Next rs
    For i = 2 To n                                     ' insertion sort (the strings sort by date)
        tmp = arr(i)
        j = i - 1
        Do While j >= 1
            If arr(j) <= tmp Then Exit Do
            arr(j + 1) = arr(j)
            j = j - 1
        Loop
        arr(j + 1) = tmp
    Next i
    MissingRuns = n
End Function

Private Function RunDates(ByVal rs As String) As String
    RunDates = Left$(rs, 13)                           ' "SSSSSS|EEEEEE"
End Function

Private Function RunText(ByVal rs As String) As String
    RunText = Mid$(rs, 15)
End Function

Private Function RunWhen(ByVal rs As String) As String
    Dim s As String, e As String
    s = Format$(CDate(CLng(Left$(rs, 6))), "yyyy/mm/dd")
    e = Format$(CDate(CLng(Mid$(rs, 8, 6))), "yyyy/mm/dd")
    If s = e Then RunWhen = s Else RunWhen = s & " - " & e
End Function

' one list row. remRun = the bar of the old version ("" for Add), addRun = the bar of the new version ("" for Delete)
Private Sub AddListRow(rowsOut As Collection, counts() As Long, ByVal lbl As String, ByVal worker As String, _
                       ByVal remRun As String, ByVal addRun As String)
    Dim cat As String, catNo As Long, whenTxt As String, firstSerial As Long, sortLabel As String
    Dim befTxt As String, aftTxt As String, textB As String, textA As String
    If Len(remRun) > 0 Then
        befTxt = RunWhen(remRun)
        textB = RunText(remRun)
    End If
    If Len(addRun) > 0 Then
        aftTxt = RunWhen(addRun)
        textA = RunText(addRun)
    End If
    If Len(remRun) = 0 Then
        cat = JpText("~8FFD~52A0"): catNo = 1         ' Add
    ElseIf Len(addRun) = 0 Then
        cat = JpText("~524A~9664"): catNo = 3         ' Delete
    Else
        cat = JpText("~5909~66F4"): catNo = 2         ' Change
    End If
    counts(catNo) = counts(catNo) + 1
    If Len(addRun) > 0 Then
        whenTxt = RunWhen(addRun)
        firstSerial = CLng(Left$(addRun, 6))
    Else
        whenTxt = RunWhen(remRun)
        firstSerial = CLng(Left$(remRun, 6))
    End If
    sortLabel = lbl
    If lbl = "FI/FO" Then sortLabel = "~" & lbl
    If Left$(lbl, 1) = JpText("~FF08") Then sortLabel = "~~" & lbl
    rowsOut.Add Array(catNo & SEP & sortLabel & SEP & lbl & SEP & Format$(firstSerial, "000000") & SEP & worker & SEP & Format$(rowsOut.Count + 1, "000000"), _
                      cat, lbl, worker, whenTxt, befTxt, aftTxt, textB, textA)
End Sub

' the bars of one worker + seiban that differ between the versions -> Add / Change / Delete rows
Private Sub EmitPair(ByVal lbl As String, ByVal worker As String, oldSet As Object, newSet As Object, rowsOut As Collection, counts() As Long)
    Dim remArr() As String, addArr() As String, usedR() As Boolean, usedA() As Boolean
    Dim nR As Long, nA As Long, i As Long, j As Long, pass As Long, ok As Boolean
    nR = MissingRuns(oldSet, newSet, remArr)
    nA = MissingRuns(newSet, oldSet, addArr)
    If nR > 0 Then ReDim usedR(1 To nR)
    If nA > 0 Then ReDim usedA(1 To nA)

    ' pair a removed bar with an added bar: 1 = same days (the text changed), 2 = same text (moved / longer / shorter),
    ' 3 = anything left in order (not for FI/FO marks)
    For pass = 1 To 3
        If pass < 3 Or lbl <> "FI/FO" Then
            For i = 1 To nR
                If Not usedR(i) Then
                    For j = 1 To nA
                        If Not usedA(j) Then
                            Select Case pass
                                Case 1: ok = (RunDates(remArr(i)) = RunDates(addArr(j)))
                                Case 2: ok = (RunText(remArr(i)) = RunText(addArr(j)))
                                Case Else: ok = True
                            End Select
                            If ok Then
                                usedR(i) = True
                                usedA(j) = True
                                AddListRow rowsOut, counts, lbl, worker, remArr(i), addArr(j)
                                Exit For
                            End If
                        End If
                    Next j
                End If
            Next i
        End If
    Next pass
    For j = 1 To nA
        If Not usedA(j) Then AddListRow rowsOut, counts, lbl, worker, "", addArr(j)
    Next j
    For i = 1 To nR
        If Not usedR(i) Then AddListRow rowsOut, counts, lbl, worker, remArr(i), ""
    Next i
End Sub

Private Function WriteSummary(ws As Worksheet, oInfo As Variant, nInfo As Variant, chg() As String, counts() As Long) As Long
    Dim re As Object, cache As Object
    Dim runsOld As Object, runsNew As Object, pairWorker As Object, pairLabel As Object, affected As Object
    Dim rowsOut As Collection
    Dim pk As Variant, oldSet As Object, newSet As Object
    Dim n As Long, i As Long, j As Long, idx As Long, tmp As String, lastRow As Long
    Dim sk() As String, ix() As Long, itm As Variant, outArr() As Variant, tt As Long

    Set re = CreateObject("VBScript.RegExp")
    re.Pattern = "\d{3}[A-Z0-9]\d{5}A"
    re.Global = False
    Set cache = CreateObject("Scripting.Dictionary")
    Set runsOld = CreateObject("Scripting.Dictionary")
    Set runsNew = CreateObject("Scripting.Dictionary")
    Set pairWorker = CreateObject("Scripting.Dictionary")
    Set pairLabel = CreateObject("Scripting.Dictionary")
    Set affected = CreateObject("Scripting.Dictionary")
    Set rowsOut = New Collection

    CollectRuns oInfo, re, cache, runsOld, pairWorker, pairLabel
    CollectRuns nInfo, re, cache, runsNew, pairWorker, pairLabel
    MarkAffected nInfo, chg, re, cache, affected

    For Each pk In affected.Keys
        Set oldSet = Nothing
        Set newSet = Nothing
        If runsOld.Exists(pk) Then Set oldSet = runsOld(pk)
        If runsNew.Exists(pk) Then Set newSet = runsNew(pk)
        EmitPair CStr(pairLabel(pk)), CStr(pairWorker(pk)), oldSet, newSet, rowsOut, counts
    Next pk

    ' Category, Seiban, Worker, When, Before, After, Text before, Text after
    ws.Range("A1:H1").Value = Array(JpText("~533A~5206"), _
                                    JpText("~88FD~756A"), _
                                    JpText("~4F5C~696D~8005"), _
                                    JpText("~65E5~4ED8"), _
                                    JpText("~5909~66F4~524D~306E~65E5~4ED8"), _
                                    JpText("~5909~66F4~5F8C~306E~65E5~4ED8"), _
                                    JpText("~5909~66F4~524D~306E~5185~5BB9"), _
                                    JpText("~5909~66F4~5F8C~306E~5185~5BB9"))
    ws.Range("A1:H1").Font.Bold = True
    ws.Range("A:H").NumberFormat = "@"                 ' dates are written as text: Excel must not turn them into dates
    n = rowsOut.Count
    If n > 0 Then
        ReDim sk(1 To n): ReDim ix(1 To n)
        For i = 1 To n
            itm = rowsOut(i)
            sk(i) = itm(0)
            ix(i) = i
        Next i
        For i = 2 To n                                 ' insertion sort of the keys (Category, Seiban, Date, Worker)
            tmp = sk(i)
            tt = ix(i)
            j = i - 1
            Do While j >= 1
                If sk(j) <= tmp Then Exit Do
                sk(j + 1) = sk(j)
                ix(j + 1) = ix(j)
                j = j - 1
            Loop
            sk(j + 1) = tmp
            ix(j + 1) = tt
        Next i
        ReDim outArr(1 To n, 1 To 8)
        For i = 1 To n
            itm = rowsOut(ix(i))
            For j = 1 To 8
                outArr(i, j) = itm(j)
            Next j
        Next i
        ws.Range(ws.Cells(2, 1), ws.Cells(n + 1, 8)).Value = outArr
        For i = 1 To n
            Select Case outArr(i, 1)
                Case JpText("~8FFD~52A0"): ws.Cells(i + 1, 1).Interior.Color = RGB(198, 239, 206)
                Case JpText("~5909~66F4"): ws.Cells(i + 1, 1).Interior.Color = RGB(255, 235, 156)
                Case JpText("~524A~9664"): ws.Cells(i + 1, 1).Interior.Color = RGB(255, 199, 206)
            End Select
        Next i
    End If
    ws.Columns("A:H").AutoFit
    If ws.Columns("E").ColumnWidth > 45 Then ws.Columns("E").ColumnWidth = 45
    If ws.Columns("F").ColumnWidth > 45 Then ws.Columns("F").ColumnWidth = 45
    If ws.Columns("G").ColumnWidth > 50 Then ws.Columns("G").ColumnWidth = 50
    If ws.Columns("H").ColumnWidth > 50 Then ws.Columns("H").ColumnWidth = 50
    ws.Range("A1:H1").AutoFilter
    WriteSummary = n
End Function

' worker + seiban pairs that have at least one changed cell (old text or new text)
Private Sub MarkAffected(info As Variant, chg() As String, re As Object, cache As Object, affected As Object)
    Dim rowKey As Object, key As Variant, r As Long, c As Long, lastCol As Long, parts() As String, t As Variant, pk As String
    Set rowKey = info(I_ROWKEY)
    lastCol = info(I_LASTCOL)
    For Each key In rowKey.Keys
        r = rowKey(key)
        For c = 1 To lastCol
            If Len(chg(r, c)) > 0 Then
                parts = Split(chg(r, c), Chr(1))
                For Each t In parts
                    If Len(CStr(t)) > 0 Then
                        pk = CStr(key) & Chr(2) & LabelOf(CStr(t), re, cache)
                        If Not affected.Exists(pk) Then affected.Add pk, True
                    End If
                Next t
            End If
        Next c
    Next key
End Sub