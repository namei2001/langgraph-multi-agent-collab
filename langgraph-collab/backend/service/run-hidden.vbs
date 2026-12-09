Option Explicit
' run-hidden.vbs - launch a command with NO visible window, then return its exit code.
'
' Why this exists: Task Scheduler starting cmd.exe directly gives the child a new
' visible console window (the black box), and wrapping the action in
' `powershell.exe -WindowStyle Hidden` does NOT help - powershell is itself a CUI
' process, so it gets the same new console and flashes it briefly. wscript.exe is a
' GUI-subsystem host: a child started from it inherits no console at all, so nothing
' is ever drawn. Measured on this machine: cmd.exe action -> 3 windows,
' powershell -WindowStyle Hidden action -> 3 windows, wscript action -> 0 windows.
'
' Usage:  wscript.exe //B //nologo run-hidden.vbs <program> [args...]
'
' //B is NOT optional. Without it, any runtime error inside this script (the common
' one being a target that no longer exists) makes Windows Script Host raise a modal
' "#32770 Windows Script Host" dialog and wait: the process never exits, the task
' stays in Running forever, and Start-ScheduledTask-level supervision sees nothing.
' Measured here: missing target + //nologo only -> process alive with a modal dialog;
' same command + //B -> exits immediately with no dialog. //B must therefore stay on
' every caller, and the error trap below turns a failed launch into a plain exit code
' so the scheduler still records it in LastTaskResult.
'
' The first argument is the program; every argument is wrapped in its own pair of
' quotes so paths containing spaces survive. The child's exit code is returned
' unchanged via WScript.Quit, which is what keeps a failed backend launch visible in
' the task's LastTaskResult instead of being swallowed.

Const ERROR_INVALID_PARAMETER = 87
Const ERROR_FILE_NOT_FOUND = 2

Dim shell, command, index, exitCode

If WScript.Arguments.Count = 0 Then
  ' Nothing to run: the caller is misconfigured.
  WScript.Quit ERROR_INVALID_PARAMETER
End If

Set shell = CreateObject("WScript.Shell")

command = Chr(34) & WScript.Arguments(0) & Chr(34)
For index = 1 To WScript.Arguments.Count - 1
  command = command & " " & Chr(34) & WScript.Arguments(index) & Chr(34)
Next

' Trap the launch failure instead of letting Windows Script Host surface it. Without
' this, a renamed or deleted target turns every wake/unlock tick into a stuck task.
On Error Resume Next
exitCode = shell.Run(command, 0, True)
If Err.Number <> 0 Then
  On Error GoTo 0
  WScript.Quit ERROR_FILE_NOT_FOUND
End If
On Error GoTo 0

' Second parameter 0 = hidden window; third True = wait for the child and report
' its exit code, so the scheduler still sees success or failure.
WScript.Quit exitCode
