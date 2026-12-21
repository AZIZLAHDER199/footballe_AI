# Only select the dedicated Colab tab and look for the exact Football AI bundle.
# No clipboard, credential, cookie, other-document content or global keyboard input.
param([switch]$FindPackage,[switch]$DownloadFromNotebook)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$automation=[System.Windows.Automation.AutomationElement]
$desktop=$automation::RootElement
function Get-ProjectNodes($node,$kind) {
    $property=New-Object System.Windows.Automation.PropertyCondition($automation::ControlTypeProperty,[System.Windows.Automation.ControlType]::$kind)
    $node.FindAll([System.Windows.Automation.TreeScope]::Descendants,$property)
}
function Get-ChromeWindows {
    $prop=New-Object System.Windows.Automation.PropertyCondition($automation::ClassNameProperty,'Chrome_WidgetWin_1')
    $desktop.FindAll([System.Windows.Automation.TreeScope]::Children,$prop)
}
function Select-ProjectTab($element) {
    $pat=$null
    if ($element.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern,[ref]$pat)) {
        $pat.Select()
        Start-Sleep -Milliseconds 1800
    }
}
function Invoke-ProjectElement($element) {
    $pat=$null
    if ($element.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern,[ref]$pat)) {
        $pat.Invoke()
        return $true
    }
    return $false
}
function Get-TrainingState {
    foreach($win in (Get-ChromeWindows)){
        $tab=Get-ProjectNodes $win TabItem | Where-Object {$_.Current.Name -match '^(Untitled12|FootballAI_Colab)\.ipynb'} | Select-Object -First 1
        if(!$tab){ continue }
        Select-ProjectTab $tab
        $doc=Get-ProjectNodes $win Document | Where-Object {$_.Current.Name -match '(Untitled12|FootballAI_Colab)\.ipynb'} | Select-Object -First 1
        if(!$doc){'Notebook inactive';continue}
        $lines=Get-ProjectNodes $doc Text | ForEach-Object {$_.Current.Name -split "`n"} | Where-Object {$_ -match '^FA: (epoch|complete|bundle|audit|source verified) '}
        if($lines){
            $lines | Select-Object -Last 3
            $lines | Set-Content -LiteralPath 'outputs/logs/drive_training.txt' -Encoding UTF8
        }
        Get-ProjectNodes $doc Button | Where-Object {$_.Current.Name -match '^(Connect|Reconnect|Disconnect|Connected|Se connecter|Reconnecter|Connexion|T4|RAM|Connecté)'} | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(25,$_.Current.Name.Length))}
        Get-ProjectNodes $doc Text | Where-Object {$_.Current.Name -match '^((FileNotFound|Runtime|Name|Permission)Error|.*football11n.zip.*(not found|No such file|introuvable))'} | Select-Object -Last 3 | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(98,$_.Current.Name.Length))}
        Get-ProjectNodes $doc Button | Where-Object {$_.Current.Name -match '^(Relancer|Se reconnecter|Reconnecter|Exécuter quand même|Ignorer|Autoriser|Fermer|OK|Cancel|Annuler|Run anyway|Connecter)' } | Select-Object -First 8 | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(36,$_.Current.Name.Length))}
        $oc=Get-ProjectNodes $doc Text
        foreach($k in @("fa_download","FA: downloading","football11n.zip","No such","FileNotFound","is not defined","does not exist","failed to execute","Erreur","Runtime disconnected","Error","TypeError","Traceback","No such file","FileNotFoundError","Error:","Traceback","Exécution en cours","Mount already","Drive not mounted","Exception:","Download complete","Missing")) {
            $num=@($oc | Where-Object {$_.Current.Name -like "*$k*"}).Count
            if($num){"$k $num"}
        }
        $oc | Where-Object {$_.Current.Name -match '(?i)(No such file|fa_download|FA: downloading|Error:|^Mounted at|OSError|FileNotFound|Error measuring|No module named)'} | Select-Object -Last 9 | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(140,$_.Current.Name.Length))}
        $oc | Where-Object {$_.Current.Name -match '^(FileNotFoundError:|NameError:|RuntimeError:|ValueError:|Traceback|.*fa_download.*)$'} | Select-Object -Last 5 | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(125,$_.Current.Name.Length))}
        if(-not $lines){'No saved training output visible'}
        if($DownloadFromNotebook -and ($lines | Where-Object {$_ -match '^FA: bundle football11n.zip 14121407 7e7404d978ff6719c78e003f0e68ed2e4fd27f5b3fc9f0a987f1b71c0e1babff'})){
            $file=Join-Path $env:USERPROFILE 'Downloads\football11n.zip'
            if(Test-Path -LiteralPath $file){'Bundle already downloaded';return}
            $buttons=Get-ProjectNodes $doc Button
            $add=@($buttons | Where-Object {$_.Current.Name -match '(Code Insérer la cellule de code|Ajouter une cellule de code|Insérer une cellule de code|Add code cell|Insert code cell|^\+? ?Code$)'})
            if(!$add.Count){
                'No insert code button'
                $buttons | Where-Object {$_.Current.Name -match 'code|cellule'} | Select-Object -First 8 | ForEach-Object {$_.Current.Name.Substring(0,[Math]::Min(65,$_.Current.Name.Length))}
                return
            }
            $add[0].Current.Name
            Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ProjectWindow {
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hwnd, int cmd);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
}
"@
            $hwnd=[IntPtr]$win.Current.NativeWindowHandle
            if([ProjectWindow]::IsIconic($hwnd)){[void][ProjectWindow]::ShowWindow($hwnd,9)}
            [void][ProjectWindow]::SetForegroundWindow($hwnd)
            Start-Sleep -Milliseconds 850
            if([ProjectWindow]::GetForegroundWindow() -ne $hwnd){
                $shell=New-Object -ComObject WScript.Shell
                [void]$shell.AppActivate($win.Current.Name)
                Start-Sleep -Milliseconds 800
            }
            if([ProjectWindow]::GetForegroundWindow() -ne $hwnd){'Notebook window not in foreground';return}
            $editors=Get-ProjectNodes $doc Edit | Where-Object {$_.Current.Name -eq 'Editor content'}
            $emptyEditors=@($editors | Where-Object {
                $value=$null
                $_.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and [string]::IsNullOrWhiteSpace($value.Current.Value) -and !$_.Current.IsOffscreen
            })
            "Visible blank editors $($emptyEditors.Count)"
            if($emptyEditors.Count -gt 0){
                $blank=$emptyEditors[$emptyEditors.Count-1]
                $blank.SetFocus()
            }else{'No existing blank cell';return}
            Start-Sleep -Milliseconds 1300
            $editor=$automation::FocusedElement
            if($editor.Current.Name -ne 'Editor content'){
                $blank=Get-ProjectNodes $doc Edit | Where-Object {
                    $value=$null
                    $_.Current.Name -eq 'Editor content' -and $_.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and [string]::IsNullOrWhiteSpace($value.Current.Value) -and !$_.Current.IsOffscreen
                } | Select-Object -Last 1
                if($blank){
                    $blank.SetFocus()
                    Start-Sleep -Milliseconds 500
                    $editor=$automation::FocusedElement
                }
            }
            $editor.Current.ControlType.ProgrammaticName
            $editor.Current.Name.Substring(0,[Math]::Min(70,$editor.Current.Name.Length))
            $editor.Current.ClassName
            $val=$null
            $empty=$false
            if($editor.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$val)){
                $empty=[string]::IsNullOrWhiteSpace($val.Current.Value)
            }
            if(!$empty -or $editor.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit -or $editor.Current.ProcessId -ne $doc.Current.ProcessId){'No verified empty editor';return}
            $cursor=$editor
            $inside=$false
            for($i=0;$i -lt 35 -and $cursor;$i++){
                if([System.Windows.Automation.Automation]::Compare($cursor,$doc)){$inside=$true;break}
                $cursor=[System.Windows.Automation.TreeWalker]::RawViewWalker.GetParent($cursor)
            }
            if(!$inside){'Notebook editor is not focused';return}
            Add-Type -AssemblyName System.Windows.Forms
            $command="from google.colab import files as fa_download; print('FA: downloading'); fa_download.download('/content/drive/MyDrive/Football_AI/football11n-v1/football11n.zip')"
            if(-not [System.Windows.Automation.Automation]::Compare($editor,$automation::FocusedElement)){return}
            if($false){

            }
            Start-Sleep -Milliseconds 400
            if([string]::IsNullOrWhiteSpace($val.Current.Value) -and [System.Windows.Automation.Automation]::Compare($editor,$automation::FocusedElement)){
                [System.Windows.Forms.SendKeys]::SendWait($command.Replace('(','{(}').Replace(')','{)}'))
                Start-Sleep -Milliseconds 500
                $inputText=$val.Current.Value.Trim()
                "Monaco text length $($inputText.Length)"
                if($inputText -match '^from google.colab'){ $inputText }
                if($inputText.StartsWith($command) -and $inputText.Length -gt $command.Length -and $inputText.Length -lt $command.Length+4 -and [System.Windows.Automation.Automation]::Compare($editor,$automation::FocusedElement)){
                    [System.Windows.Forms.SendKeys]::SendWait('{END}'+'{BS}'*($inputText.Length-$command.Length))
                }
            }
            Start-Sleep -Milliseconds 500
            if([System.Windows.Automation.Automation]::Compare($editor,$automation::FocusedElement) -and $val.Current.Value.Trim() -eq $command){
                [System.Windows.Forms.SendKeys]::SendWait('^{ENTER}')
                'Download cell executed'
                for($n=0;$n -lt 35;$n++){
                    if(Test-Path -LiteralPath $file){'Bundle received';return}
                    Start-Sleep -Seconds 1
                }
                'Download pending'
            }else{'Download cell not executed, focus or text mismatch'}
        }
        return
    }
}
function Find-TrainingBundle {
    $file=Join-Path $env:USERPROFILE 'Downloads\football11n.zip'
    if(Test-Path -LiteralPath $file){'Bundle already downloaded';return}
    $search='https://drive.google.com/drive/u/0/search?q=type%3Aarchive%20football11n.zip'
    $chrome='C:\Program Files\Google\Chrome\Application\chrome.exe'
    $win=$null
    for($attempt=0;$attempt -lt 1;$attempt++){
        foreach($w in (Get-ChromeWindows)){
            $t=Get-ProjectNodes $w TabItem | Where-Object {$_.Current.Name -match '(football11n(.zip)?.*|Résultats de recherche.*|Search results.*|Recherche.*)Google Drive'} | Select-Object -First 1
            if($t){
                $win=$w
                Select-ProjectTab $t
                break
            }
        }
        if($win){break}

        Start-Sleep -Seconds 1
    }
    if(!$win){'Drive project search tab unavailable';return}
    $doc=Get-ProjectNodes $win Document | Where-Object {$_.Current.Name -match 'Google Drive'} | Select-Object -First 1

    $matchesExact=$false
    foreach($a in (Get-ProjectNodes $win Edit)){
        $val=$null
        if($a.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$val) -and $val.Current.Value -match 'football11n(.zip)?'){
            $matchesExact=$true
            break
        }
    }
    if(!$matchesExact){'Cannot verify project search phrase';return}
    'Project search verified'
    if(!$doc){$doc=Get-ProjectNodes $win Document | Select-Object -First 1}
    if(!$doc){'Drive project document unavailable';return}
    Start-Sleep -Seconds 2
    $all=$doc.FindAll([System.Windows.Automation.TreeScope]::Descendants,[System.Windows.Automation.Condition]::TrueCondition)
        'Drive titles with project name'
    $all | Where-Object {$_.Current.Name -like '*football11n*'} | Select-Object -First 6 | ForEach-Object { $_.Current.ControlType.ProgrammaticName;($_.Current.Name -replace '(?i)[^ ]+@[^ ]+', 'hidden').Substring(0,[Math]::Min(45,($_.Current.Name -replace '(?i)[^ ]+@[^ ]+', 'hidden').Length)) }
    $items=@($all | Where-Object {$_.Current.Name -match '^football11n\.zip(\b|$)'})
    if(!$items.Count){'Archive not found';return}
    "Archive nodes $($items.Count)"
    foreach($item in $items){
        $item.Current.ControlType.ProgrammaticName
        $row=$item
        for($i=0;$i -le 6;$i++){
            if(!$row -or $row.Current.ControlType -eq [System.Windows.Automation.ControlType]::Document){break}
            $below=$row.FindAll([System.Windows.Automation.TreeScope]::Descendants,[System.Windows.Automation.Condition]::TrueCondition)
            if($below.Count -gt 85){break}
            $btn=@($below | Where-Object {$_.Current.Name -match '^(Download|Télécharger|تنزيل)( football11n\.zip)?$'})
            if($btn.Count -eq 1 -and ($below | Where-Object {$_.Current.Name -eq 'football11n.zip'})){
                if(Invoke-ProjectElement $btn[0]){
                    'Requested bundle download'
                    for($n=0;$n -lt 40;$n++){
                        if(Test-Path -LiteralPath $file){'Download complete';return}
                        Start-Sleep -Seconds 1
                    }
                    'Download pending'
                    return
                }
            }
            $row=[System.Windows.Automation.TreeWalker]::ControlViewWalker.GetParent($row)
        }
    }
}
Get-TrainingState
if($FindPackage){Find-TrainingBundle}
