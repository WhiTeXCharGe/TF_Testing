Attribute VB_Name = "SharePointOperations"
Option Explicit

Private Type BookInfo
    Name As String
    Extension As String
    SheetNames() As String
    SheetCount As Long
    HasVba As Boolean
End Type

Private Type ExcelState
    DisplayAlerts As Boolean
    ScreenUpdating As Boolean
    AskToUpdateLinks As Boolean
    EnableEvents As Boolean
    AutomationSecurity As Long
    Captured As Boolean
End Type

Private state As ExcelState, expected As BookInfo, actual As BookInfo
Private target As Workbook, resultBook As Workbook, referenceBook As Workbook
Private oldSheet As Worksheet, newSheet As Worksheet, sourceSheet As Worksheet
Private fso As Object, resultDir As String, resultCopy As String
Private referenceDir As String, referenceCopy As String, referenceName As String
Private targetName As String, oldName As String, failure As String, cleanup As String
Private saveStarted As Boolean, saveCompleted As Boolean, verifying As Boolean
Private autoSaveWasOn As Boolean, autoSaveRestored As Boolean, restoring As Boolean
Private comparisonCompleted As Boolean, targetChanged As Boolean, replacementPrepared As Boolean
Private valueDiff As Double, formulaDiff As Double, shapeDiff As Double
Private validations As Collection

Public Function Inspect(ByVal sharePointUrl As String) As String
    Dim state As ExcelState, book As Workbook, info As BookInfo
    Dim failure As String, cleanup As String, result As String
    On Error GoTo Failed

    ValidateUrl sharePointUrl
    PrepareExcel state
    Set book = OpenBook(sharePointUrl, True)
    ReadBookInfo book, info
    result = InfoJson(info)
    GoTo Finished

Failed:
    failure = ErrorText(Err.Number, Err.Description)
Finished:
    CloseBook book, cleanup
    RestoreExcel state, cleanup
    If Len(cleanup) > 0 Then failure = JoinFailure(failure, cleanup)
    If Len(failure) > 0 Then
        Inspect = ResultJson(False, "error", "inspect_failed", failure, "")
    Else
        Inspect = ResultJson(True, "ok", "", "", result)
    End If
End Function

Public Function SaveCopyAsLocal(ByVal sharePointUrl As String, _
                                ByVal destinationPath As String) As String
    Dim state As ExcelState, source As Workbook, copy As Workbook
    Dim info As BookInfo, copyInfo As BookInfo, fso As Object
    Dim failure As String, cleanup As String, result As String, tempDir As String, tempCopy As String
    On Error GoTo Failed

    ValidateUrl sharePointUrl
    Set fso = CreateObject("Scripting.FileSystemObject")
    ValidateLocalPath fso, destinationPath
    If fso.FileExists(destinationPath) Or fso.FolderExists(destinationPath) Then
        Err.Raise vbObjectError + 1, , "Copy destination already exists"
    End If
    PrepareExcel state
    Set source = OpenBook(sharePointUrl, True)
    ReadBookInfo source, info
    If StrComp(FileExtension(destinationPath), info.Extension, vbTextCompare) <> 0 Then
        Err.Raise vbObjectError + 2, , "Copy extension does not match the source"
    End If
    CreateTempPath fso, info.Extension, info.Name, tempDir, tempCopy
    source.SaveCopyAs tempCopy
    fso.CopyFile tempCopy, destinationPath, False
    source.Close SaveChanges:=False
    Set source = Nothing
    Set copy = OpenBook(destinationPath, True)
    ReadBookInfo copy, copyInfo
    If StrComp(copyInfo.Name, fso.GetFileName(destinationPath), vbBinaryCompare) <> 0 _
       Or StrComp(copyInfo.Extension, info.Extension, vbTextCompare) <> 0 Then
        Err.Raise vbObjectError + 3, , "Saved copy name or extension does not match"
    End If
    result = InfoJson(info)
    GoTo Finished

Failed:
    failure = ErrorText(Err.Number, Err.Description)
Finished:
    CloseBook copy, cleanup
    CloseBook source, cleanup
    RemoveComparisonCopy fso, tempDir, tempCopy, cleanup
    RestoreExcel state, cleanup
    If Len(cleanup) > 0 Then failure = JoinFailure(failure, cleanup)
    If Len(failure) > 0 Then
        SaveCopyAsLocal = ResultJson(False, "error", "copy_failed", failure, "")
    Else
        SaveCopyAsLocal = ResultJson(True, "ok", "", "", result)
    End If
End Function

Public Function SaveWorkbookAndVerify(ByVal sharePointUrl As String, _
                                      ByVal resultPath As String, _
                                      ByVal sheetName As String, _
                                      ByVal referencePath As String, _
                                      ByVal expectationJson As String) As String
    SaveWorkbookAndVerify = ResultJson(False, "error", "pre_save_failed", _
        "SaveWorkbookAndVerify must be executed by the Excel VBA worker", "")
End Function

Public Function PrepareWorkbookReplacement(ByVal sharePointUrl As String, _
                                           ByVal resultPath As String, _
                                           ByVal sheetName As String, _
                                           ByVal referencePath As String, _
                                           ByVal expectationJson As String) As String
    Dim openedBook As Workbook, details As String

    If replacementPrepared Then
        PrepareWorkbookReplacement = ResultJson(False, "error", "pre_save_failed", _
            "Error -2147221438: A replacement is already prepared", "")
        Exit Function
    End If
    ResetReplacementState
    On Error GoTo Failed
    ValidateUrl sharePointUrl
    ParseExpectation expectationJson, expected
    If Len(sheetName) = 0 Then Err.Raise vbObjectError + 4, , "Target sheet name is empty"
    Set fso = CreateObject("Scripting.FileSystemObject")
    ValidateLocalPath fso, resultPath
    ValidateLocalPath fso, referencePath
    If Not fso.FileExists(resultPath) Then Err.Raise vbObjectError + 5, , "Result workbook not found"
    If Not fso.FileExists(referencePath) Then Err.Raise vbObjectError + 5, , "Reference workbook not found"
    If StrComp(fso.GetAbsolutePathName(resultPath), fso.GetAbsolutePathName(referencePath), vbTextCompare) = 0 _
       Or StrComp(fso.GetAbsolutePathName(resultPath), ThisWorkbook.FullName, vbTextCompare) = 0 _
       Or StrComp(fso.GetAbsolutePathName(referencePath), ThisWorkbook.FullName, vbTextCompare) = 0 Then
        Err.Raise vbObjectError + 6, , "Workbook paths must be distinct from each other and the macro workbook"
    End If
    If StrComp(FileExtension(resultPath), expected.Extension, vbTextCompare) <> 0 _
       Or StrComp(FileExtension(referencePath), expected.Extension, vbTextCompare) <> 0 Then
        Err.Raise vbObjectError + 7, , "Local workbook extension does not match"
    End If

    CreateTempPath fso, expected.Extension, expected.Name, resultDir, resultCopy
    CreateTempPath fso, expected.Extension, expected.Name, referenceDir, referenceCopy
    If StrComp(fso.GetFileName(resultCopy), fso.GetFileName(referenceCopy), vbTextCompare) = 0 Then
        Err.Raise vbObjectError + 40, , "Temporary workbook names are not distinct"
    End If
    fso.CopyFile resultPath, resultCopy, False
    fso.CopyFile referencePath, referenceCopy, False
    PrepareExcel state
    Set target = OpenBook(sharePointUrl, False)
    If target.ReadOnly Then Err.Raise vbObjectError + 8, , "Target workbook is read-only"
    ReadBookInfo target, actual
    RequireExpected actual, expected, True
    RequireTargetSheet target, sheetName
    If target.ProtectStructure Then Err.Raise vbObjectError + 41, , "Target workbook structure is protected"
    Set resultBook = OpenBook(resultCopy, True)
    ReadBookInfo resultBook, actual
    RequireExpected actual, expected, False
    RequireTargetSheet resultBook, sheetName
    Set referenceBook = OpenBook(referenceCopy, True)
    ReadBookInfo referenceBook, actual
    RequireExpected actual, expected, False
    RequireTargetSheet referenceBook, sheetName
    Set sourceSheet = resultBook.Worksheets(sheetName)
    Set validations = CaptureValidation(sourceSheet)

    targetName = target.Name
    autoSaveWasOn = target.AutoSaveOn
    If autoSaveWasOn Then
        target.AutoSaveOn = False
        Set target = Application.Workbooks(targetName)
    End If
    If target.AutoSaveOn Then Err.Raise vbObjectError + 9, , "Cannot disable AutoSave"

    CompareWorksheets referenceBook.Worksheets(sheetName), target.Worksheets(sheetName), _
                      valueDiff, formulaDiff, shapeDiff
    targetChanged = (valueDiff <> 0 Or formulaDiff <> 0 Or shapeDiff <> 0)
    comparisonCompleted = True
    referenceName = referenceBook.Name
    CloseBook referenceBook, cleanup
    If Len(cleanup) > 0 Then GoTo Finished
    For Each openedBook In Application.Workbooks
        If StrComp(openedBook.Name, referenceName, vbTextCompare) = 0 Then
            Set referenceBook = openedBook
            Err.Raise vbObjectError + 46, , "Reference workbook did not close"
        End If
    Next openedBook
    Set openedBook = Nothing
    RemoveComparisonCopy fso, referenceDir, referenceCopy, cleanup
    If Len(cleanup) > 0 Then GoTo Finished
    referenceDir = "": referenceCopy = ""
    oldName = TemporarySheetName(target)
    Set oldSheet = target.Worksheets(sheetName)
    Application.DisplayAlerts = False
    oldSheet.Name = oldName
    replacementPrepared = True
    details = ",""replacement_prepared"":true" & _
              ",""external_copy_required"":true" & _
              ",""target_book"":" & JsonString(target.Name) & _
              ",""source_book"":" & JsonString(resultBook.Name) & _
              ",""sheet_name"":" & JsonString(sheetName) & _
              ",""old_sheet_name"":" & JsonString(oldName) & _
              ",""target_sheet_count"":" & CStr(target.Sheets.Count) & _
              ",""result_dir"":" & JsonString(resultDir) & _
              ",""result_copy"":" & JsonString(resultCopy) & _
              ",""auto_save_was_on"":" & JsonBoolean(autoSaveWasOn) & _
              ",""target_sheet_changed"":" & JsonBoolean(targetChanged)
    PrepareWorkbookReplacement = ResultJson(True, "ok", "", "", details)
    Exit Function

Failed:
    failure = ErrorText(Err.Number, Err.Description)
Finished:
    PrepareWorkbookReplacement = FinishReplacement()
End Function

Private Function CompleteWorkbookReplacement() As String
    Dim details As String
    On Error GoTo Failed
    If Not replacementPrepared Then
        Err.Raise vbObjectError + 59, , "Replacement is not prepared"
    End If

    Set newSheet = target.Sheets(oldSheet.Index - 1)
    If StrComp(newSheet.Name, sourceSheet.Name, vbBinaryCompare) <> 0 Then
        newSheet.Name = sourceSheet.Name
    End If
    RestoreValidation newSheet, validations, resultBook, oldName, sourceSheet.Name
    RemoveConflictingLocalNames target, newSheet, sourceSheet
    RetargetReplacement target, oldSheet, newSheet, resultBook, oldName, sourceSheet.Name
    RequireNoReplacementReferences target, oldSheet, resultBook.Name, oldName

    valueDiff = 0: formulaDiff = 0: shapeDiff = 0
    CompareReplacement sourceSheet, newSheet, resultBook.Name, valueDiff, formulaDiff, shapeDiff
    If valueDiff <> 0 Or formulaDiff <> 0 Or shapeDiff <> 0 Then
        Err.Raise vbObjectError + 42, , "Replacement worksheet verification failed" & _
            " (values=" & CStr(valueDiff) & ", formulas=" & CStr(formulaDiff) & _
            ", shapes=" & CStr(shapeDiff) & ")"
    End If
    RequireMatchingValidation sourceSheet, newSheet, resultBook
    oldSheet.Delete
    Set oldSheet = Nothing

    saveStarted = True
    target.Save
    If Not target.Saved Then Err.Raise vbObjectError + 43, , "Workbook save did not complete"
    saveCompleted = True
    If autoSaveWasOn Then
        restoring = True
        target.AutoSaveOn = True
        Set target = Application.Workbooks(targetName)
        If Not target.AutoSaveOn Then Err.Raise vbObjectError + 44, , "Cannot restore AutoSave"
        autoSaveRestored = True
        restoring = False
    End If
    verifying = True
    RequireTargetSheet target, sourceSheet.Name
    If SheetNameExists(target, oldName) Then Err.Raise vbObjectError + 45, , "Old worksheet remains"
    valueDiff = 0: formulaDiff = 0: shapeDiff = 0
    CompareReplacement sourceSheet, target.Worksheets(sourceSheet.Name), resultBook.Name, _
                       valueDiff, formulaDiff, shapeDiff
    If valueDiff <> 0 Or formulaDiff <> 0 Or shapeDiff <> 0 Then
        Err.Raise vbObjectError + 10, , "Saved worksheet verification failed"
    End If
    RequireMatchingValidation sourceSheet, target.Worksheets(sourceSheet.Name), resultBook
    verifying = False
    GoTo Finished

Failed:
    failure = ErrorText(Err.Number, Err.Description)
Finished:
    CompleteWorkbookReplacement = FinishReplacement()
End Function

Public Function CompleteWorkbookAndVerify() As String
    If Not replacementPrepared Then
        CompleteWorkbookAndVerify = ResultJson(False, "error", "pre_save_failed", _
            "Error -2147221437: Replacement is not prepared", "")
        Exit Function
    End If
    CompleteWorkbookAndVerify = CompleteWorkbookReplacement()
End Function

Public Function AbortWorkbookReplacement(Optional ByVal reason As String = "") As String
    Dim details As String
    If Len(reason) = 0 Then reason = "Replacement copy was aborted"
    failure = reason
    If Not replacementPrepared Then
        details = ",""save_completed"":false,""auto_save_was_on"":false," _
                  & """auto_save_restored"":false"
        AbortWorkbookReplacement = ResultJson(False, "error", "pre_save_failed", failure, details)
        Exit Function
    End If
    AbortWorkbookReplacement = FinishReplacement()
End Function

Private Function FinishReplacement() As String
    Dim details As String
    RestoreAlerts state, cleanup
    CloseBook referenceBook, cleanup
    CloseBook resultBook, cleanup
    CloseBook target, cleanup
    RemoveComparisonCopy fso, referenceDir, referenceCopy, cleanup
    RemoveComparisonCopy fso, resultDir, resultCopy, cleanup
    RestoreExcel state, cleanup
    If Len(cleanup) > 0 Then failure = JoinFailure(failure, cleanup)
    If Len(failure) > 0 And autoSaveWasOn And Not autoSaveRestored Then
        failure = JoinFailure(failure, "AutoSave was not restored")
    End If
    details = ",""save_completed"":" & JsonBoolean(saveCompleted) & _
              ",""auto_save_was_on"":" & JsonBoolean(autoSaveWasOn) & _
              ",""auto_save_restored"":" & JsonBoolean(autoSaveRestored)
    If comparisonCompleted Then details = details & ",""target_sheet_changed"":" & JsonBoolean(targetChanged)
    replacementPrepared = False
    If Len(failure) > 0 Then
        If saveStarted Then
            If restoring Then
                FinishReplacement = ResultJson(False, "unknown", "autosave_restore_failed", failure, details)
            ElseIf verifying Then
                FinishReplacement = ResultJson(False, "unknown", "verification_failed", failure, details)
            Else
                FinishReplacement = ResultJson(False, "unknown", "publication_unknown", failure, details)
            End If
        Else
            FinishReplacement = ResultJson(False, "error", "pre_save_failed", failure, details)
        End If
    Else
        FinishReplacement = ResultJson(True, "ok", "", "", details)
    End If
End Function

Private Sub ResetReplacementState()
    Set target = Nothing
    Set resultBook = Nothing
    Set referenceBook = Nothing
    Set oldSheet = Nothing
    Set newSheet = Nothing
    Set sourceSheet = Nothing
    Set fso = Nothing
    Set validations = Nothing
    ClearBookInfo expected
    ClearBookInfo actual
    state.Captured = False
    resultDir = "": resultCopy = "": referenceDir = "": referenceCopy = ""
    referenceName = "": targetName = "": oldName = "": failure = "": cleanup = ""
    saveStarted = False: saveCompleted = False: verifying = False
    autoSaveWasOn = False: autoSaveRestored = False: restoring = False
    comparisonCompleted = False: targetChanged = False
    valueDiff = 0: formulaDiff = 0: shapeDiff = 0
End Sub

Private Sub ClearBookInfo(ByRef info As BookInfo)
    info.Name = "": info.Extension = "": info.SheetCount = 0: info.HasVba = False
    Erase info.SheetNames
End Sub

Public Function TestSaveAndEnableAutoSave(ByVal sharePointUrl As String) As String
    Dim state As ExcelState, book As Workbook
    Dim bookName As String, failure As String, cleanup As String
    Dim saveStarted As Boolean
    On Error GoTo Failed

    ValidateUrl sharePointUrl
    PrepareExcel state
    Set book = OpenBook(sharePointUrl, False)
    If book.ReadOnly Then Err.Raise vbObjectError + 8, , "Test workbook is read-only"
    bookName = book.Name
    If book.AutoSaveOn Then
        book.AutoSaveOn = False
        Set book = Application.Workbooks(bookName)
    End If
    If book.AutoSaveOn Then Err.Raise vbObjectError + 9, , "AutoSave is enabled before save"

    saveStarted = True
    book.Save
    Set book = Application.Workbooks(bookName)
    book.AutoSaveOn = True
    Set book = Application.Workbooks(bookName)
    If Not book.AutoSaveOn Then Err.Raise vbObjectError + 18, , "AutoSave is not enabled after save"
    GoTo Finished

Failed:
    failure = ErrorText(Err.Number, Err.Description)
Finished:
    CloseBook book, cleanup
    RestoreExcel state, cleanup
    If Len(cleanup) > 0 Then failure = JoinFailure(failure, cleanup)
    If Len(failure) > 0 Then
        If saveStarted Then
            TestSaveAndEnableAutoSave = ResultJson(False, "unknown", "test_save_unknown", failure, "")
        Else
            TestSaveAndEnableAutoSave = ResultJson(False, "error", "test_pre_save_failed", failure, "")
        End If
    Else
        TestSaveAndEnableAutoSave = ResultJson(True, "ok", "", "", ",""auto_save_on"":true")
    End If
End Function

Private Sub ValidateUrl(ByVal url As String)
    Dim slash As Long, host As String
    If LCase$(Left$(url, 8)) <> "https://" Or InStr(url, "\") > 0 Then
        Err.Raise vbObjectError + 11, , "Expected an HTTPS workbook URL"
    End If
    slash = InStr(9, url, "/")
    If slash = 0 Then Err.Raise vbObjectError + 12, , "Workbook URL has no path"
    host = Mid$(url, 9, slash - 9)
    If Len(host) = 0 Or InStr(host, "@") > 0 Or InStr(host, " ") > 0 Then
        Err.Raise vbObjectError + 13, , "Invalid workbook URL host"
    End If
End Sub

Private Sub ValidateLocalPath(ByVal fso As Object, ByVal path As String)
    If Len(path) < 4 Or Mid$(path, 2, 2) <> ":\" Or _
       Not (UCase$(Left$(path, 1)) Like "[A-Z]") Then
        Err.Raise vbObjectError + 14, , "Expected an absolute local path"
    End If
    If Not fso.FolderExists(fso.GetParentFolderName(path)) Then
        Err.Raise vbObjectError + 15, , "Parent folder does not exist"
    End If
End Sub

Private Function FileExtension(ByVal name As String) As String
    Dim pos As Long
    pos = InStrRev(name, ".")
    If pos = 0 Then Err.Raise vbObjectError + 16, , "Workbook has no extension"
    FileExtension = LCase$(Mid$(name, pos))
    If FileExtension <> ".xlsx" And FileExtension <> ".xlsm" Then
        Err.Raise vbObjectError + 17, , "Unsupported workbook extension"
    End If
End Function

Private Sub PrepareExcel(ByRef state As ExcelState)
    state.DisplayAlerts = Application.DisplayAlerts
    state.ScreenUpdating = Application.ScreenUpdating
    state.AskToUpdateLinks = Application.AskToUpdateLinks
    state.EnableEvents = Application.EnableEvents
    state.AutomationSecurity = Application.AutomationSecurity
    state.Captured = True
    Application.AskToUpdateLinks = False
    Application.EnableEvents = False
    Application.ScreenUpdating = False
    Application.AutomationSecurity = 3
End Sub

Private Function OpenBook(ByVal path As String, ByVal readOnly As Boolean) As Workbook
    Set OpenBook = Application.Workbooks.Open(Filename:=path, UpdateLinks:=0, _
                                             ReadOnly:=readOnly, IgnoreReadOnlyRecommended:=True, _
                                             AddToMru:=False)
End Function

Private Sub ReadBookInfo(ByVal book As Workbook, ByRef info As BookInfo)
    Dim i As Long
    info.Name = book.Name
    info.Extension = FileExtension(info.Name)
    info.SheetCount = book.Sheets.Count
    If info.SheetCount = 0 Then Err.Raise vbObjectError + 18, , "Workbook has no sheets"
    ReDim info.SheetNames(1 To info.SheetCount)
    For i = 1 To info.SheetCount
        info.SheetNames(i) = book.Sheets(i).Name
    Next i
    info.HasVba = book.HasVBProject
End Sub

Private Sub RequireExpected(ByRef actual As BookInfo, ByRef expected As BookInfo, ByVal checkName As Boolean)
    Dim i As Long
    If checkName Then
        If StrComp(actual.Name, expected.Name, vbBinaryCompare) <> 0 Then
            Err.Raise vbObjectError + 19, , "Target workbook name does not match"
        End If
    End If
    If actual.Extension <> expected.Extension Or actual.HasVba <> expected.HasVba _
       Or actual.SheetCount <> expected.SheetCount Then
        Err.Raise vbObjectError + 20, , "Workbook structure does not match expectation"
    End If
    For i = 1 To actual.SheetCount
        If StrComp(actual.SheetNames(i), expected.SheetNames(i), vbBinaryCompare) <> 0 Then
            Err.Raise vbObjectError + 21, , "Workbook sheet names or order do not match"
        End If
    Next i
End Sub

Private Sub RequireTargetSheet(ByVal book As Workbook, ByVal name As String)
    Dim sheet As Object, matches As Long
    For Each sheet In book.Worksheets
        If StrComp(sheet.Name, name, vbBinaryCompare) = 0 Then
            matches = matches + 1
            If sheet.Visible <> xlSheetVisible Then
                Err.Raise vbObjectError + 22, , "Target worksheet is not visible"
            End If
        End If
    Next sheet
    If matches <> 1 Then Err.Raise vbObjectError + 23, , "Target worksheet not found"
End Sub

Private Sub CreateTempPath(ByVal fso As Object, ByVal extension As String, ByVal targetName As String, _
                           ByRef folder As String, ByRef copy As String)
    Dim candidate As String, name As String, attempt As Long
    candidate = fso.BuildPath(fso.GetSpecialFolder(2).Path, "plan_assist_vba_" & fso.GetTempName)
    fso.CreateFolder candidate
    folder = candidate
    For attempt = 1 To 10
        name = fso.GetTempName & extension
        If StrComp(name, targetName, vbTextCompare) <> 0 And _
           StrComp(name, ThisWorkbook.Name, vbTextCompare) <> 0 Then
            copy = fso.BuildPath(folder, name)
            Exit Sub
        End If
    Next attempt
    Err.Raise vbObjectError + 39, , "Cannot choose a distinct temporary workbook name"
End Sub

Private Sub RemoveComparisonCopy(ByVal fso As Object, ByVal folder As String, ByVal copy As String, _
                                 ByRef cleanup As String)
    On Error Resume Next
    If Len(copy) > 0 Then
        If fso.FileExists(copy) Then fso.DeleteFile copy, True
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Delete comparison copy: " & Err.Description)
        Err.Clear
    End If
    If Len(folder) > 0 Then
        RmDir folder
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Delete comparison folder: " & Err.Description)
        Err.Clear
    End If
    On Error GoTo 0
End Sub

Private Function SheetNameExists(ByVal book As Workbook, ByVal name As String) As Boolean
    Dim sheet As Object
    For Each sheet In book.Sheets
        If StrComp(sheet.Name, name, vbTextCompare) = 0 Then
            SheetNameExists = True
            Exit Function
        End If
    Next sheet
End Function

Private Function TemporarySheetName(ByVal book As Workbook) As String
    Dim i As Long, candidate As String
    For i = 1 To 10000
        candidate = "old sheet " & CStr(i)
        If Not SheetNameExists(book, candidate) Then
            TemporarySheetName = candidate
            Exit Function
        End If
    Next i
    Err.Raise vbObjectError + 46, , "Cannot choose a temporary worksheet name"
End Function

Private Function ValidationCells(ByVal sheet As Worksheet) As Range
    Dim number As Long, description As String
    On Error Resume Next
    Err.Clear
    Set ValidationCells = sheet.UsedRange.SpecialCells(xlCellTypeAllValidation)
    number = Err.Number
    description = Err.Description
    Err.Clear
    On Error GoTo 0
    If number <> 0 And number <> 1004 Then Err.Raise number, , description
End Function

Private Function CaptureValidation(ByVal sheet As Worksheet) As Collection
    Dim result As New Collection, cells As Range, cell As Range, spec(0 To 13) As Variant
    Dim validation As Validation, kind As Long, operation As Long
    Set cells = ValidationCells(sheet)
    If Not cells Is Nothing Then
        For Each cell In cells.Cells
            Set validation = cell.Validation
            kind = validation.Type
            spec(0) = cell.Address
            spec(1) = kind
            spec(2) = validation.AlertStyle
            operation = 0
            spec(4) = "": spec(5) = ""
            If kind <> xlValidateInputOnly Then
                spec(4) = validation.Formula1
                If kind <> xlValidateList And kind <> xlValidateCustom Then
                    operation = validation.Operator
                    If operation = xlBetween Or operation = xlNotBetween Then spec(5) = validation.Formula2
                End If
            End If
            spec(3) = operation
            spec(6) = validation.IgnoreBlank
            spec(7) = False
            If kind = xlValidateList Then spec(7) = validation.InCellDropdown
            spec(8) = validation.ShowInput
            spec(9) = validation.ShowError
            spec(10) = validation.InputTitle
            spec(11) = validation.InputMessage
            spec(12) = validation.ErrorTitle
            spec(13) = validation.ErrorMessage
            result.Add spec
        Next cell
    End If
    Set CaptureValidation = result
End Function

Private Sub ApplyValidation(ByVal cell As Range, ByVal spec As Variant)
    Dim validation As Validation
    Set validation = cell.Validation
    validation.Delete
    Select Case CLng(spec(1))
        Case xlValidateInputOnly
            validation.Add Type:=spec(1), AlertStyle:=spec(2)
        Case xlValidateList, xlValidateCustom
            validation.Add Type:=spec(1), AlertStyle:=spec(2), Formula1:=spec(4)
        Case Else
            If spec(3) = xlBetween Or spec(3) = xlNotBetween Then
                validation.Add Type:=spec(1), AlertStyle:=spec(2), Operator:=spec(3), _
                               Formula1:=spec(4), Formula2:=spec(5)
            Else
                validation.Add Type:=spec(1), AlertStyle:=spec(2), Operator:=spec(3), Formula1:=spec(4)
            End If
    End Select
    On Error Resume Next
    validation.IgnoreBlank = spec(6)
    If spec(1) = xlValidateList Then validation.InCellDropdown = spec(7)
    validation.ShowInput = spec(8)
    validation.ShowError = spec(9)
    validation.InputTitle = spec(10)
    validation.InputMessage = spec(11)
    validation.ErrorTitle = spec(12)
    validation.ErrorMessage = spec(13)
    Err.Clear
    On Error GoTo 0
End Sub

Private Function ValidationMatches(ByVal cell As Range, ByVal spec As Variant, _
                                  ByVal source As Workbook) As Boolean
    Dim validation As Validation, kind As Long, operation As Long
    On Error GoTo NoMatch
    Set validation = cell.Validation
    kind = validation.Type
    operation = 0
    If kind <> CLng(spec(1)) Or validation.AlertStyle <> CLng(spec(2)) Then Exit Function
    If kind <> xlValidateInputOnly Then
        If StrComp(ComparableFormula(validation.Formula1, source), _
                   ComparableFormula(CStr(spec(4)), source), vbBinaryCompare) <> 0 Then Exit Function
        If kind <> xlValidateList And kind <> xlValidateCustom Then
            operation = validation.Operator
            If operation = xlBetween Or operation = xlNotBetween Then
                If StrComp(ComparableFormula(validation.Formula2, source), _
                           ComparableFormula(CStr(spec(5)), source), vbBinaryCompare) <> 0 Then Exit Function
            End If
        End If
    End If
    If operation <> CLng(spec(3)) Or validation.IgnoreBlank <> CBool(spec(6)) Then Exit Function
    If kind = xlValidateList And validation.InCellDropdown <> CBool(spec(7)) Then Exit Function
    If validation.ShowInput <> CBool(spec(8)) Or validation.ShowError <> CBool(spec(9)) Then Exit Function
    If StrComp(validation.InputTitle, CStr(spec(10)), vbBinaryCompare) <> 0 _
       Or StrComp(validation.InputMessage, CStr(spec(11)), vbBinaryCompare) <> 0 _
       Or StrComp(validation.ErrorTitle, CStr(spec(12)), vbBinaryCompare) <> 0 _
       Or StrComp(validation.ErrorMessage, CStr(spec(13)), vbBinaryCompare) <> 0 Then Exit Function
    ValidationMatches = True
NoMatch:
End Function

Private Sub RestoreValidation(ByVal sheet As Worksheet, ByVal specs As Collection, _
                              ByVal source As Workbook, ByVal oldName As String, _
                              ByVal newName As String)
    Dim spec As Variant, formula1 As String, formula2 As String
    For Each spec In specs
        If Not ValidationMatches(sheet.Range(spec(0)), spec, source) Then
            formula1 = RewriteReference(CStr(spec(4)), oldName, newName, source, True)
            formula2 = RewriteReference(CStr(spec(5)), oldName, newName, source, True)
            spec(4) = formula1
            spec(5) = formula2
            ApplyValidation sheet.Range(spec(0)), spec
        End If
    Next spec
End Sub

Private Function ReplaceOutsideStrings(ByVal text As String, ByVal find As String, _
                                       ByVal replacement As String) As String
    Dim i As Long, start As Long, quoted As Boolean, output As String
    start = 1
    i = 1
    Do While i <= Len(text)
        If Mid$(text, i, 1) = """" Then
            If quoted Then
                If Mid$(text, i + 1, 1) = """" Then
                    i = i + 2
                Else
                    output = output & Mid$(text, start, i - start + 1)
                    start = i + 1
                    quoted = False
                    i = i + 1
                End If
            Else
                output = output & Replace(Mid$(text, start, i - start), find, replacement, , , vbTextCompare)
                start = i
                quoted = True
                i = i + 1
            End If
        Else
            i = i + 1
        End If
    Loop
    If quoted Then Err.Raise vbObjectError + 57, , "Unterminated quoted string in reference"
    ReplaceOutsideStrings = output & Replace(Mid$(text, start), find, replacement, , , vbTextCompare)
End Function

Private Function ReplaceOldReference(ByVal text As String, ByVal oldName As String, _
                                     ByVal newName As String) As String
    Dim oldEscaped As String, newEscaped As String
    oldEscaped = Replace(oldName, "'", "''")
    newEscaped = Replace(newName, "'", "''")
    text = ReplaceOutsideStrings(text, "'" & oldEscaped & "'!", "'" & newEscaped & "'!")
    text = ReplaceOutsideStrings(text, ":" & oldEscaped & "'!", ":" & newEscaped & "'!")
    text = ReplaceOutsideStrings(text, "'" & oldEscaped & ":", "'" & newEscaped & ":")
    ReplaceOldReference = text
End Function

Private Function ReplaceSheetReference(ByVal text As String, ByVal prefix As String, _
                                       ByVal sheetName As String) As String
    Dim quoted As String
    quoted = "'" & Replace(sheetName, "'", "''") & "'!"
    text = ReplaceOutsideStrings(text, "'" & prefix & Replace(sheetName, "'", "''") & "'!", quoted)
    text = ReplaceOutsideStrings(text, prefix & sheetName & "!", quoted)
    ReplaceSheetReference = text
End Function

Private Function ReplaceSourceReferences(ByVal text As String, ByVal source As Workbook) As String
    Dim sheet As Object, prefix As String
    prefix = "[" & source.Name & "]"
    For Each sheet In source.Sheets
        text = ReplaceSheetReference(text, prefix, sheet.Name)
    Next sheet
    ReplaceSourceReferences = text
End Function

Private Function RewriteReference(ByVal text As String, ByVal oldName As String, _
                                  ByVal newName As String, ByVal source As Workbook, _
                                  ByVal replaceSource As Boolean) As String
    text = ReplaceOldReference(text, oldName, newName)
    If replaceSource Then text = ReplaceSourceReferences(text, source)
    RewriteReference = text
End Function

Private Sub RetargetSheetFormulas(ByVal sheet As Worksheet, ByVal oldName As String, _
                                  ByVal newName As String, ByVal source As Workbook, _
                                  ByVal replaceSource As Boolean)
    Dim cell As Range, original As String, rewritten As String
    For Each cell In sheet.UsedRange.Cells
        If cell.HasFormula Then
            original = cell.Formula2
            rewritten = RewriteReference(original, oldName, newName, source, replaceSource)
            If StrComp(original, rewritten, vbBinaryCompare) <> 0 Then cell.Formula2 = rewritten
        End If
    Next cell
End Sub

Private Sub RetargetValidation(ByVal sheet As Worksheet, ByVal oldName As String, _
                               ByVal newName As String, ByVal source As Workbook, _
                               ByVal replaceSource As Boolean)
    Dim specs As Collection, spec As Variant, first As String, second As String
    Set specs = CaptureValidation(sheet)
    For Each spec In specs
        first = RewriteReference(CStr(spec(4)), oldName, newName, source, replaceSource)
        second = RewriteReference(CStr(spec(5)), oldName, newName, source, replaceSource)
        If StrComp(first, CStr(spec(4)), vbBinaryCompare) <> 0 _
           Or StrComp(second, CStr(spec(5)), vbBinaryCompare) <> 0 Then
            spec(4) = first
            spec(5) = second
            ApplyValidation sheet.Range(spec(0)), spec
        End If
    Next spec
End Sub

Private Function SplitSeriesArgs(ByVal formula As String) As Variant
    Dim body As String, i As Long, ch As String, quoted As Boolean, doubleQuoted As Boolean
    Dim depth As Long, current As String, parts() As String, count As Long
    body = formula
    If UCase$(Left$(body, 8)) <> "=SERIES(" Or Right$(body, 1) <> ")" Then
        Err.Raise vbObjectError + 47, , "Unsupported chart series formula"
    End If
    body = Mid$(body, 9, Len(body) - 9)
    ReDim parts(0 To 0)
    For i = 1 To Len(body)
        ch = Mid$(body, i, 1)
        If ch = "'" And Not doubleQuoted Then
            quoted = Not quoted
        ElseIf ch = """" And Not quoted Then
            doubleQuoted = Not doubleQuoted
        ElseIf Not quoted And Not doubleQuoted Then
            If ch = "(" Or ch = "{" Then depth = depth + 1
            If ch = ")" Or ch = "}" Then depth = depth - 1
        End If
        If ch = "," And Not quoted And Not doubleQuoted And depth = 0 Then
            parts(count) = current
            count = count + 1
            ReDim Preserve parts(0 To count)
            current = ""
        Else
            current = current & ch
        End If
    Next i
    If quoted Or doubleQuoted Or depth <> 0 Then Err.Raise vbObjectError + 48, , "Invalid chart series formula"
    parts(count) = current
    SplitSeriesArgs = parts
End Function

Private Sub RetargetChart(ByVal chart As Chart, ByVal oldName As String, ByVal newName As String, _
                          ByVal source As Workbook, ByVal replaceSource As Boolean)
    Dim series As Series, original As String, rewritten As String
    Dim before As Variant, after As Variant, i As Long
    For Each series In chart.SeriesCollection
        original = series.Formula
        rewritten = RewriteReference(original, oldName, newName, source, replaceSource)
        If StrComp(original, rewritten, vbBinaryCompare) <> 0 Then
            before = SplitSeriesArgs(original)
            after = SplitSeriesArgs(rewritten)
            If UBound(before) <> UBound(after) Then Err.Raise vbObjectError + 49, , "Invalid chart series"
            For i = 0 To UBound(after)
                If before(i) <> after(i) Then
                    Select Case i
                        Case 0: series.Name = "=" & after(i)
                        Case 1: series.XValues = "=" & after(i)
                        Case 2: series.Values = "=" & after(i)
                        Case 4: series.BubbleSizes = "=" & after(i)
                        Case Else: Err.Raise vbObjectError + 50, , "Unsupported chart series argument"
                    End Select
                End If
            Next i
        End If
    Next series
End Sub

Private Function NameIsOnSheet(ByVal item As Name, ByVal sheet As Worksheet) As Boolean
    Dim parent As Object
    Set parent = item.Parent
    If TypeName(parent) = "Worksheet" Then NameIsOnSheet = (parent Is sheet)
End Function

Private Function ShortName(ByVal name As String) As String
    ShortName = Mid$(name, InStrRev(name, "!") + 1)
End Function

Private Sub RemoveConflictingLocalNames(ByVal target As Workbook, ByVal newSheet As Worksheet, _
                                        ByVal sourceSheet As Worksheet)
    Dim sourceNames As Object, targetNames As Object, item As Name, key As String, i As Long
    Set sourceNames = CreateObject("Scripting.Dictionary")
    Set targetNames = CreateObject("Scripting.Dictionary")
    sourceNames.CompareMode = vbTextCompare
    targetNames.CompareMode = vbTextCompare
    For Each item In sourceSheet.Names
        key = ShortName(item.Name)
        If Not sourceNames.Exists(key) Then sourceNames.Add key, True
    Next item
    For Each item In target.Names
        If TypeName(item.Parent) = "Workbook" Then
            key = item.Name
            If Not targetNames.Exists(key) Then targetNames.Add key, True
        End If
    Next item
    For i = newSheet.Names.Count To 1 Step -1
        Set item = newSheet.Names(i)
        key = ShortName(item.Name)
        If targetNames.Exists(key) And Not sourceNames.Exists(key) Then item.Delete
    Next i
End Sub

Private Sub RetargetReplacement(ByVal target As Workbook, ByVal oldSheet As Worksheet, _
                                ByVal newSheet As Worksheet, ByVal source As Workbook, _
                                ByVal oldName As String, ByVal newName As String)
    Dim sheet As Worksheet, chart As Chart, chartObject As ChartObject, item As Name
    Dim original As String, rewritten As String, replaceSource As Boolean
    For Each sheet In target.Worksheets
        If Not sheet Is oldSheet Then
            replaceSource = (sheet Is newSheet)
            RetargetSheetFormulas sheet, oldName, newName, source, replaceSource
            RetargetValidation sheet, oldName, newName, source, replaceSource
            For Each chartObject In sheet.ChartObjects
                RetargetChart chartObject.Chart, oldName, newName, source, replaceSource
            Next chartObject
        End If
    Next sheet
    For Each chart In target.Charts
        RetargetChart chart, oldName, newName, source, False
    Next chart
    For Each item In target.Names
        If Not NameIsOnSheet(item, oldSheet) Then
            original = item.RefersTo
            rewritten = RewriteReference(original, oldName, newName, source, True)
            If StrComp(original, rewritten, vbBinaryCompare) <> 0 Then item.RefersTo = rewritten
        End If
    Next item
End Sub

Private Sub RequireNoReference(ByVal text As String, ByVal oldName As String, ByVal sourceName As String)
    If InStr(1, text, oldName, vbTextCompare) > 0 _
       Or InStr(1, text, "[" & sourceName & "]", vbTextCompare) > 0 Then
        Err.Raise vbObjectError + 51, , "A worksheet reference could not be retargeted"
    End If
End Sub

Private Sub CheckChartReferences(ByVal chart As Chart, ByVal oldName As String, ByVal sourceName As String)
    Dim series As Series
    For Each series In chart.SeriesCollection
        RequireNoReference series.Formula, oldName, sourceName
    Next series
End Sub

Private Sub RequireNoReplacementReferences(ByVal target As Workbook, ByVal oldSheet As Worksheet, _
                                           ByVal sourceName As String, ByVal oldName As String)
    Dim sheet As Worksheet, found As Range, chart As Chart, chartObject As ChartObject, item As Name
    Dim specs As Collection, spec As Variant
    For Each sheet In target.Worksheets
        If Not sheet Is oldSheet Then
            Set found = sheet.UsedRange.Find(What:=oldName, LookIn:=xlFormulas, _
                                             LookAt:=xlPart, MatchCase:=False)
            If Not found Is Nothing Then
                Err.Raise vbObjectError + 51, , "A worksheet reference could not be retargeted"
            End If
            Set found = sheet.UsedRange.Find(What:="[" & sourceName & "]", LookIn:=xlFormulas, _
                                             LookAt:=xlPart, MatchCase:=False)
            If Not found Is Nothing Then
                Err.Raise vbObjectError + 51, , "A worksheet reference could not be retargeted"
            End If
            Set specs = CaptureValidation(sheet)
            For Each spec In specs
                RequireNoReference CStr(spec(4)), oldName, sourceName
                RequireNoReference CStr(spec(5)), oldName, sourceName
            Next spec
            For Each chartObject In sheet.ChartObjects
                CheckChartReferences chartObject.Chart, oldName, sourceName
            Next chartObject
        End If
    Next sheet
    For Each chart In target.Charts
        CheckChartReferences chart, oldName, sourceName
    Next chart
    For Each item In target.Names
        If Not NameIsOnSheet(item, oldSheet) Then RequireNoReference item.RefersTo, oldName, sourceName
    Next item
End Sub

Private Function ComparableFormula(ByVal formula As String, ByVal source As Workbook) As String
    Dim sheet As Object
    formula = ReplaceSourceReferences(formula, source)
    For Each sheet In source.Sheets
        formula = ReplaceSheetReference(formula, "", sheet.Name)
    Next sheet
    ComparableFormula = formula
End Function

Private Sub RequireMatchingValidation(ByVal sourceSheet As Worksheet, ByVal newSheet As Worksheet, _
                                      ByVal source As Workbook)
    Dim expected As Collection, actual As Collection, byAddress As Object
    Dim spec As Variant, other As Variant, i As Long
    Set expected = CaptureValidation(sourceSheet)
    Set actual = CaptureValidation(newSheet)
    If expected.Count <> actual.Count Then Err.Raise vbObjectError + 53, , "Validation count differs"
    Set byAddress = CreateObject("Scripting.Dictionary")
    byAddress.CompareMode = vbBinaryCompare
    For Each spec In actual
        byAddress.Add CStr(spec(0)), spec
    Next spec
    For Each spec In expected
        If Not byAddress.Exists(CStr(spec(0))) Then Err.Raise vbObjectError + 54, , "Validation is missing"
        other = byAddress(CStr(spec(0)))
        For i = 1 To 13
            If i = 4 Or i = 5 Then
                If StrComp(ComparableFormula(CStr(spec(i)), source), _
                           ComparableFormula(CStr(other(i)), source), vbBinaryCompare) <> 0 Then
                    Err.Raise vbObjectError + 55, , "Validation formula differs"
                End If
            ElseIf Not SameValue(spec(i), other(i)) Then
                Err.Raise vbObjectError + 56, , "Validation settings differ"
            End If
        Next i
    Next spec
End Sub

Private Sub CompareReplacement(ByVal source As Worksheet, ByVal replacement As Worksheet, _
                               ByVal sourceName As String, ByRef valueDiff As Double, _
                               ByRef formulaDiff As Double, ByRef shapeDiff As Double)
    If StrComp(source.Parent.Name, sourceName, vbBinaryCompare) <> 0 Then
        Err.Raise vbObjectError + 52, , "Source workbook changed during verification"
    End If
    CompareWorksheets source, replacement, valueDiff, formulaDiff, shapeDiff, True
End Sub

Private Sub CompareWorksheets(ByVal leftSheet As Worksheet, ByVal rightSheet As Worksheet, _
                              ByRef valueDiff As Double, ByRef formulaDiff As Double, _
                              ByRef shapeDiff As Double, Optional ByVal replacement As Boolean = False)
    Dim leftUsed As Range, rightUsed As Range, topRow As Long, bottomRow As Long
    Dim leftCol As Long, rightCol As Long, row As Long, col As Long
    Dim endRow As Long, endCol As Long, r As Long, c As Long
    Dim leftRange As Range, rightRange As Range, leftValues As Variant, rightValues As Variant
    Dim leftFormulas As Variant, rightFormulas As Variant, lv As Variant, rv As Variant
    Dim lf As Variant, rf As Variant, shape As Object, names As Object, count As Variant
    Dim leftHasFormula As Boolean, rightHasFormula As Boolean
    Dim shapeKey As String

    Set names = CreateObject("Scripting.Dictionary")
    names.CompareMode = vbBinaryCompare
    For Each shape In leftSheet.Shapes
        shapeKey = ShapeComparisonKey(shape, replacement)
        If names.Exists(shapeKey) Then
            names(shapeKey) = names(shapeKey) + 1
        Else
            names.Add shapeKey, 1
        End If
    Next shape
    For Each shape In rightSheet.Shapes
        shapeKey = ShapeComparisonKey(shape, replacement)
        If names.Exists(shapeKey) Then
            names(shapeKey) = names(shapeKey) - 1
            If names(shapeKey) = 0 Then names.Remove shapeKey
        Else
            shapeDiff = shapeDiff + 1
        End If
    Next shape
    For Each count In names.Items
        shapeDiff = shapeDiff + count
    Next count

    Set leftUsed = leftSheet.UsedRange
    Set rightUsed = rightSheet.UsedRange
    topRow = MinLong(leftUsed.Row, rightUsed.Row)
    leftCol = MinLong(leftUsed.Column, rightUsed.Column)
    bottomRow = MaxLong(leftUsed.Row + leftUsed.Rows.Count - 1, rightUsed.Row + rightUsed.Rows.Count - 1)
    rightCol = MaxLong(leftUsed.Column + leftUsed.Columns.Count - 1, rightUsed.Column + rightUsed.Columns.Count - 1)
    For row = topRow To bottomRow Step 128
        endRow = MinLong(row + 127, bottomRow)
        For col = leftCol To rightCol Step 128
            endCol = MinLong(col + 127, rightCol)
            Set leftRange = leftSheet.Range(leftSheet.Cells(row, col), leftSheet.Cells(endRow, endCol))
            Set rightRange = rightSheet.Range(rightSheet.Cells(row, col), rightSheet.Cells(endRow, endCol))
            leftValues = leftRange.Value2
            rightValues = rightRange.Value2
            leftFormulas = leftRange.Formula2
            rightFormulas = rightRange.Formula2
            For r = 1 To endRow - row + 1
                For c = 1 To endCol - col + 1
                    lv = ArrayValue(leftValues, r, c)
                    rv = ArrayValue(rightValues, r, c)
                    lf = ArrayValue(leftFormulas, r, c)
                    rf = ArrayValue(rightFormulas, r, c)
                    leftHasFormula = leftRange.Cells(r, c).HasFormula
                    rightHasFormula = rightRange.Cells(r, c).HasFormula
                    If replacement And (leftHasFormula Or rightHasFormula) Then
                        If leftHasFormula <> rightHasFormula Then
                            formulaDiff = formulaDiff + 1
                        ElseIf StrComp(ComparableFormula(CStr(lf), leftSheet.Parent), _
                                       ComparableFormula(CStr(rf), leftSheet.Parent), vbBinaryCompare) <> 0 Then
                            formulaDiff = formulaDiff + 1
                        End If
                    Else
                        If Not SameValue(lv, rv) Then valueDiff = valueDiff + 1
                        If Not SameValue(lf, rf) Then
                            If leftHasFormula Or rightHasFormula Then formulaDiff = formulaDiff + 1
                        ElseIf VarType(lf) = vbString Then
                            If Left$(CStr(lf), 1) = "=" Then
                                If leftHasFormula <> rightHasFormula Then formulaDiff = formulaDiff + 1
                            End If
                        End If
                    End If
                Next c
            Next r
        Next col
    Next row
End Sub

Private Function ShapeComparisonKey(ByVal shape As Object, ByVal structural As Boolean) As String
    If Not structural Then
        ShapeComparisonKey = shape.Name
        Exit Function
    End If
    ShapeComparisonKey = CStr(shape.Type) & "|" & _
        Format$(shape.Left, "0.0000") & "|" & Format$(shape.Top, "0.0000") & "|" & _
        Format$(shape.Width, "0.0000") & "|" & Format$(shape.Height, "0.0000")
End Function

Private Function ArrayValue(ByRef values As Variant, ByVal row As Long, ByVal col As Long) As Variant
    If IsArray(values) Then
        ArrayValue = values(row, col)
    Else
        ArrayValue = values
    End If
End Function

Private Function SameValue(ByVal left As Variant, ByVal right As Variant) As Boolean
    If VarType(left) <> VarType(right) Then Exit Function
    Select Case VarType(left)
        Case vbEmpty, vbNull
            SameValue = True
        Case vbError
            SameValue = (CStr(left) = CStr(right))
        Case vbString
            SameValue = (StrComp(left, right, vbBinaryCompare) = 0)
        Case Else
            SameValue = (left = right)
    End Select
End Function

Private Function MinLong(ByVal a As Long, ByVal b As Long) As Long
    If a < b Then MinLong = a Else MinLong = b
End Function

Private Function MaxLong(ByVal a As Long, ByVal b As Long) As Long
    If a > b Then MaxLong = a Else MaxLong = b
End Function

Private Sub CloseBook(ByRef book As Workbook, ByRef cleanup As String)
    On Error Resume Next
    If Not book Is Nothing Then
        book.Close SaveChanges:=False
        If Err.Number <> 0 Then
            cleanup = JoinFailure(cleanup, "Close workbook: " & Err.Description)
        Else
            Set book = Nothing
        End If
        Err.Clear
    End If
    On Error GoTo 0
End Sub

Private Sub RestoreAlerts(ByRef state As ExcelState, ByRef cleanup As String)
    On Error Resume Next
    If state.Captured Then
        Application.DisplayAlerts = state.DisplayAlerts
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore DisplayAlerts: " & Err.Description)
        Err.Clear
    End If
    On Error GoTo 0
End Sub

Private Sub RestoreExcel(ByRef state As ExcelState, ByRef cleanup As String)
    On Error Resume Next
    If state.Captured Then
        Application.DisplayAlerts = state.DisplayAlerts
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore DisplayAlerts: " & Err.Description)
        Err.Clear
        Application.ScreenUpdating = state.ScreenUpdating
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore ScreenUpdating: " & Err.Description)
        Err.Clear
        Application.AskToUpdateLinks = state.AskToUpdateLinks
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore AskToUpdateLinks: " & Err.Description)
        Err.Clear
        Application.EnableEvents = state.EnableEvents
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore EnableEvents: " & Err.Description)
        Err.Clear
        Application.AutomationSecurity = state.AutomationSecurity
        If Err.Number <> 0 Then cleanup = JoinFailure(cleanup, "Restore AutomationSecurity: " & Err.Description)
        Err.Clear
    End If
    On Error GoTo 0
End Sub

Private Function JoinFailure(ByVal first As String, ByVal second As String) As String
    If Len(first) = 0 Then JoinFailure = second Else JoinFailure = first & "; " & second
End Function

Private Function ErrorText(ByVal number As Long, ByVal description As String) As String
    ErrorText = "Error " & CStr(number) & ": " & description
End Function

Private Function JsonBoolean(ByVal value As Boolean) As String
    If value Then JsonBoolean = "true" Else JsonBoolean = "false"
End Function

Private Function JsonString(ByVal value As String) As String
    Dim i As Long, code As Long, ch As String, output As String
    output = """"
    For i = 1 To Len(value)
        ch = Mid$(value, i, 1)
        code = AscW(ch) And &HFFFF&
        Select Case code
            Case 34, 92
                output = output & "\" & ch
            Case 0 To 31
                output = output & "\u" & Right$("0000" & Hex$(code), 4)
            Case Else
                output = output & ch
        End Select
    Next i
    JsonString = output & """"
End Function

Private Function InfoJson(ByRef info As BookInfo) As String
    Dim i As Long, sheets As String
    sheets = "["
    For i = 1 To info.SheetCount
        If i > 1 Then sheets = sheets & ","
        sheets = sheets & JsonString(info.SheetNames(i))
    Next i
    sheets = sheets & "]"
    InfoJson = ",""name"":" & JsonString(info.Name) & _
               ",""extension"":" & JsonString(info.Extension) & _
               ",""sheet_names"":" & sheets & _
               ",""has_vba"":" & JsonBoolean(info.HasVba)
End Function

Private Function ResultJson(ByVal ok As Boolean, ByVal status As String, ByVal code As String, _
                            ByVal message As String, ByVal details As String) As String
    ResultJson = "{""ok"":" & JsonBoolean(ok) & ",""status"":" & JsonString(status) & _
                 ",""error_code"":" & JsonString(code) & ",""message"":" & JsonString(message) & details & "}"
End Function

Private Sub ParseExpectation(ByVal text As String, ByRef info As BookInfo)
    Dim pos As Long, key As String, seen As Object, item As String
    Set seen = CreateObject("Scripting.Dictionary")
    seen.CompareMode = vbBinaryCompare
    pos = 1
    ExpectCharacter text, pos, "{"
    Do
        SkipWhitespace text, pos
        If Mid$(text, pos, 1) = "}" Then Exit Do
        key = ParseString(text, pos)
        If seen.Exists(key) Then Err.Raise vbObjectError + 26, , "Duplicate expectation field"
        seen.Add key, True
        ExpectCharacter text, pos, ":"
        Select Case key
            Case "name"
                info.Name = ParseString(text, pos)
            Case "extension"
                info.Extension = ParseString(text, pos)
            Case "has_vba"
                info.HasVba = ParseBoolean(text, pos)
            Case "sheet_names"
                ExpectCharacter text, pos, "["
                SkipWhitespace text, pos
                If Mid$(text, pos, 1) <> "]" Then
                    Do
                        item = ParseString(text, pos)
                        If Len(item) = 0 Then Err.Raise vbObjectError + 27, , "Empty sheet name"
                        info.SheetCount = info.SheetCount + 1
                        ReDim Preserve info.SheetNames(1 To info.SheetCount)
                        info.SheetNames(info.SheetCount) = item
                        SkipWhitespace text, pos
                        If Mid$(text, pos, 1) <> "," Then Exit Do
                        pos = pos + 1
                    Loop
                End If
                ExpectCharacter text, pos, "]"
            Case Else
                Err.Raise vbObjectError + 28, , "Unknown expectation field"
        End Select
        SkipWhitespace text, pos
        If Mid$(text, pos, 1) <> "," Then Exit Do
        pos = pos + 1
        SkipWhitespace text, pos
        If Mid$(text, pos, 1) = "}" Then Err.Raise vbObjectError + 29, , "Trailing JSON comma"
    Loop
    ExpectCharacter text, pos, "}"
    SkipWhitespace text, pos
    If pos <= Len(text) Or seen.Count <> 4 Or info.SheetCount = 0 Then
        Err.Raise vbObjectError + 30, , "Incomplete or invalid expectation"
    End If
    If FileExtension(info.Name) <> info.Extension Then
        Err.Raise vbObjectError + 31, , "Expectation name and extension do not match"
    End If
End Sub

Private Sub SkipWhitespace(ByVal text As String, ByRef pos As Long)
    Do While pos <= Len(text)
        Select Case Mid$(text, pos, 1)
            Case " ", vbTab, vbCr, vbLf
                pos = pos + 1
            Case Else
                Exit Do
        End Select
    Loop
End Sub

Private Sub ExpectCharacter(ByVal text As String, ByRef pos As Long, ByVal expected As String)
    SkipWhitespace text, pos
    If Mid$(text, pos, 1) <> expected Then Err.Raise vbObjectError + 32, , "Invalid expectation JSON"
    pos = pos + 1
End Sub

Private Function ParseBoolean(ByVal text As String, ByRef pos As Long) As Boolean
    SkipWhitespace text, pos
    If Mid$(text, pos, 4) = "true" Then
        ParseBoolean = True
        pos = pos + 4
    ElseIf Mid$(text, pos, 5) = "false" Then
        ParseBoolean = False
        pos = pos + 5
    Else
        Err.Raise vbObjectError + 33, , "Expected JSON boolean"
    End If
End Function

Private Function ParseString(ByVal text As String, ByRef pos As Long) As String
    Dim ch As String, escaped As String, digits As String, code As Long, output As String
    ExpectCharacter text, pos, """"
    Do While pos <= Len(text)
        ch = Mid$(text, pos, 1)
        pos = pos + 1
        If ch = """" Then
            ParseString = output
            Exit Function
        ElseIf ch = "\" Then
            If pos > Len(text) Then Err.Raise vbObjectError + 34, , "Incomplete JSON escape"
            escaped = Mid$(text, pos, 1)
            pos = pos + 1
            Select Case escaped
                Case """", "\", "/": output = output & escaped
                Case "b": output = output & ChrW(8)
                Case "f": output = output & ChrW(12)
                Case "n": output = output & vbLf
                Case "r": output = output & vbCr
                Case "t": output = output & vbTab
                Case "u"
                    digits = Mid$(text, pos, 4)
                    If Len(digits) <> 4 Or digits Like "*[!0-9A-Fa-f]*" Then
                        Err.Raise vbObjectError + 35, , "Invalid Unicode escape"
                    End If
                    code = CLng("&H" & digits)
                    output = output & ChrW(code)
                    pos = pos + 4
                Case Else
                    Err.Raise vbObjectError + 36, , "Invalid JSON escape"
            End Select
        Else
            If (AscW(ch) And &HFFFF&) < 32 Then Err.Raise vbObjectError + 37, , "Invalid JSON string"
            output = output & ch
        End If
    Loop
    Err.Raise vbObjectError + 38, , "Unterminated JSON string"
End Function
