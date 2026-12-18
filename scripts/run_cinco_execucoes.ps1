# Cinco execucoes: cadeia retomavel, um processo por script e por semente.
#
# Cada etapa grava um manifesto na pasta da semente; a cadeia pula o que ja
# tem manifesto com estado "ok" e NAO para se uma etapa falhar. Cada etapa
# tem um log proprio em outputs\logs\<RunRoot>\ e uma linha em
# outputs\metrics\<RunRoot>\cadeia.csv; ao final, o registro em Markdown e
# gerado de novo a partir desse arquivo e dos manifestos.
#
# Uso (da raiz do repositorio):
#   powershell -ExecutionPolicy Bypass -File scripts\run_cinco_execucoes.ps1 -LogregOnly
#       ensaio em CPU: so a regressao logistica, na pasta ensaio_cpu
#   powershell -ExecutionPolicy Bypass -File scripts\run_cinco_execucoes.ps1 -Stage ENSAIO
#       ensaio de continuidade (GPU, cerca de 1 h): scripts 24 e 20 com a semente 42
#   powershell -ExecutionPolicy Bypass -File scripts\run_cinco_execucoes.ps1
#       as cinco execucoes, na ordem do plano: B, C, D, A, PLM, XAI, CV, AGG
#   ... -Stage B,C            so alguns blocos
#   ... -Seeds 42,7           so algumas sementes (so as cinco do plano; -AnySeed libera outras)
#   ... -DryRun               mostra o que rodaria, sem rodar
#
# Blocos: B entre corpora (30, 20, 17); C remocao (29, 25, 24, 23); D Extrativa (27);
# A desempenho em distribuicao (33: referencia e redes); PLM (33: tres modelos de
# linguagem); XAI (21); CV validacao cruzada (35); AGG agregacao (34).
#
# A cadeia nao comeca com codigo alterado fora do commit (use -AllowDirty para
# ensaios). Codigo de saida: numero de etapas que falharam.
#
# Resultado de cada etapa: "ok"; "falhou" (manifesto sem estado "ok"); ou
# "ok_aborto_ao_fechar" (manifesto "ok" e codigo de saida diferente de zero: o
# script gravou tudo e o Windows abortou o processo no encerramento, caso
# conhecido com CUDA; a etapa esta concluida e nao conta como falha).
# (Arquivo mantido em ASCII puro: o PowerShell 5.1 le .ps1 sem BOM em cp1252.)
#
# -Seeds e -Stage sao lidos como texto e separados aqui: com "powershell -File",
# uma lista como "-Seeds 42,7" chega como UMA cadeia e, lida como inteiro,
# viraria a semente 427.

param(
    [string[]]$Seeds = @("42", "7", "2024", "123", "999"),
    [string[]]$Stage = @("B", "C", "D", "A", "PLM", "XAI", "CV", "AGG"),
    [string]$RunRoot = "cinco_execucoes",
    [switch]$LogregOnly,
    [switch]$AnySeed,
    [switch]$AllowDirty,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
if ($LogregOnly -and $RunRoot -eq "cinco_execucoes") { $RunRoot = "ensaio_cpu" }
$py = "python"
if (Test-Path ".venv\Scripts\python.exe") { $py = ".venv\Scripts\python.exe" }
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path "outputs\metrics" $RunRoot
$logDir = Join-Path "outputs\logs" $RunRoot
$chainCsv = Join-Path $runDir "cadeia.csv"
$planSeeds = @(42, 7, 2024, 123, 999)
$knownStages = @("ENSAIO", "B", "C", "D", "A", "PLM", "XAI", "CV", "AGG")
$seedList = @()
foreach ($tok in @($Seeds | ForEach-Object { $_ -split "[,;\s]+" } | Where-Object { $_ -ne "" })) {
    $n = 0
    if (-not [int]::TryParse($tok, [ref]$n)) {
        Write-Host ("Semente invalida: '{0}'. A cadeia nao comeca." -f $tok)
        exit 2
    }
    if (-not $AnySeed -and -not ($planSeeds -contains $n)) {
        Write-Host ("Semente {0} fora do plano ({1}). A cadeia nao comeca; use -AnySeed se for de proposito." -f $n, ($planSeeds -join ", "))
        exit 2
    }
    if (-not ($seedList -contains $n)) { $seedList += $n }
}
if ($seedList.Count -eq 0) { Write-Host "Nenhuma semente. A cadeia nao comeca."; exit 2 }
$stages = @($Stage | ForEach-Object { $_ -split "[,;\s]+" } | Where-Object { $_ -ne "" } | ForEach-Object { $_.ToUpper() })
foreach ($st in $stages) {
    if (-not ($knownStages -contains $st)) {
        Write-Host ("Bloco desconhecido: '{0}'. Blocos: {1}. A cadeia nao comeca." -f $st, ($knownStages -join ", "))
        exit 2
    }
}
if ($stages.Count -eq 0) { Write-Host "Nenhum bloco. A cadeia nao comeca."; exit 2 }

if (-not $LogregOnly -and -not $AllowDirty -and -not $DryRun) {
    $dirty = git status --porcelain --untracked-files=normal -- scripts src configs
    if ($dirty) {
        Write-Host "Codigo com alteracao fora do commit; a cadeia nao comeca:"
        $dirty | ForEach-Object { Write-Host ("  " + $_) }
        Write-Host "Faca o commit antes de rodar, ou use -AllowDirty em ensaios."
        exit 2
    }
}

function Test-ManifestOk([string]$path) {
    if (-not (Test-Path $path)) { return $false }
    try { $m = Get-Content -Raw -Encoding UTF8 $path | ConvertFrom-Json } catch { return $false }
    return ($m.estado -eq "ok")
}

$steps = New-Object System.Collections.ArrayList
function Add-Step([string]$stage, [string]$id, [string]$script, [string]$cmdArgs, [string]$seed, [string[]]$manifests) {
    [void]$steps.Add(@{ stage = $stage; id = $id; script = $script; args = $cmdArgs; seed = $seed; manifests = $manifests })
}
function Add-SeedStep([string]$stage, [string]$id, [string]$script, [string]$extra, [int]$seed, [string[]]$names) {
    $cmdArgs = ("--train-seed {0} --run-root {1} {2}" -f $seed, $RunRoot, $extra).Trim()
    $manifests = @($names | ForEach-Object { "seed_{0}/manifest_{1}.json" -f $seed, $_ })
    Add-Step $stage $id $script $cmdArgs ([string]$seed) $manifests
}

$skipEns = ""
$skip3 = ""
if ($LogregOnly) { $skipEns = "--skip-ensemble"; $skip3 = "--skip-ensemble --skip-bert" }

if ($stages -contains "ENSAIO") {
    Add-SeedStep "ENSAIO" "24" "scripts\24_temporal_masking.py" "" 42 @("24_temporal_masking")
    Add-SeedStep "ENSAIO" "20" "scripts\20_bert_ft_clean_multiseed.py" "" 42 @("20_bert_ft_clean_multiseed")
    Add-Step "ENSAIO" "34" "scripts\34_aggregate_five_runs.py" ("--run-root {0} --seeds 42 --allow-incomplete" -f $RunRoot) "42" @()
}
if ($stages -contains "B") {
    foreach ($s in $seedList) {
        Add-SeedStep "B" "30" "scripts\30_direct_fakebr_ens2_baseline.py" $skipEns $s @("30_direct_fakebr_ens2_baseline")
        if (-not $LogregOnly) {
            Add-SeedStep "B" "20" "scripts\20_bert_ft_clean_multiseed.py" "" $s @("20_bert_ft_clean_multiseed")
            Add-SeedStep "B" "17" "scripts\17_cross_dataset_inverse.py" "" $s @("17_cross_dataset_inverse")
        }
    }
}
if ($stages -contains "C") {
    foreach ($s in $seedList) {
        Add-SeedStep "C" "29" "scripts\29_entity_masking.py" $skip3 $s @("29_entity_masking")
        Add-SeedStep "C" "25" "scripts\25_symmetric_summarization.py" $skip3 $s @("25_symmetric_summarization")
        Add-SeedStep "C" "24" "scripts\24_temporal_masking.py" $skip3 $s @("24_temporal_masking")
        Add-SeedStep "C" "23" "scripts\23_temporal_window.py" $skip3 $s @("23_temporal_window")
    }
}
if ($stages -contains "D") {
    foreach ($s in $seedList) {
        Add-SeedStep "D" "27" "scripts\27_extrativa_clean_eval.py" $skip3 $s @("27_extrativa_clean_eval")
    }
}
if ($stages -contains "A") {
    foreach ($s in $seedList) {
        if ($LogregOnly) {
            Add-SeedStep "A" "33-logreg" "scripts\33_iid_five_runs.py" "--only logreg" $s @("33_iid_five_runs_logreg")
        } else {
            Add-SeedStep "A" "33-redes" "scripts\33_iid_five_runs.py" "--only baselines deep" $s @("33_iid_five_runs_baselines", "33_iid_five_runs_deep")
        }
    }
}
if (($stages -contains "PLM") -and -not $LogregOnly) {
    foreach ($s in $seedList) {
        foreach ($part in @("plm_bert_large", "plm_xlm_r", "plm_mdeberta")) {
            Add-SeedStep "PLM" ("33-" + $part) "scripts\33_iid_five_runs.py" ("--only " + $part) $s @("33_iid_five_runs_" + $part)
        }
    }
}
if (($stages -contains "XAI") -and -not $LogregOnly) {
    foreach ($s in $seedList) {
        Add-SeedStep "XAI" "21" "scripts\21_xai_triangulation.py" "" $s @("21_xai_triangulation")
    }
}
if ($stages -contains "CV") {
    # O script 35 e retomavel por divisao; roda sempre e pula o que ja gravou.
    $cvArgs = "--run-root {0}" -f $RunRoot
    if ($LogregOnly) { $cvArgs = $cvArgs + " --skip-bert" }
    Add-Step "CV" "35" "scripts\35_cv_main_classifiers.py" $cvArgs "42" @()
}
if ($stages -contains "AGG") {
    $aggArgs = "--run-root {0} --seeds {1}" -f $RunRoot, ($seedList -join " ")
    if ($LogregOnly) { $aggArgs = $aggArgs + " --allow-incomplete" }
    Add-Step "AGG" "34" "scripts\34_aggregate_five_runs.py" $aggArgs "todas" @()
}

Write-Host ("Cadeia {0}: {1} etapas, pasta {2}, blocos {3}, sementes {4}" -f $stamp, $steps.Count, $runDir, ($stages -join ","), ($seedList -join ","))
if ($DryRun) {
    foreach ($s in $steps) {
        $done = ($s.manifests.Count -gt 0)
        foreach ($m in $s.manifests) { if (-not (Test-ManifestOk (Join-Path $runDir $m))) { $done = $false } }
        $tag = "rodaria"
        if ($done) { $tag = "pularia" }
        Write-Host ("[{0}] {1,-7} {2} {3} {4}" -f $tag, $s.stage, $py, $s.script, $s.args)
    }
    exit 0
}

New-Item -ItemType Directory -Force $runDir | Out-Null
New-Item -ItemType Directory -Force $logDir | Out-Null
if (-not (Test-Path $chainCsv)) {
    "inicio,fim,etapa,script,argumentos,semente,duracao_min,codigo_de_saida,resultado,manifestos,log" | Set-Content -Encoding ASCII $chainCsv
}

$summary = @()
$nFail = 0
$nAbort = 0
$t0 = Get-Date
foreach ($s in $steps) {
    $done = ($s.manifests.Count -gt 0)
    foreach ($m in $s.manifests) { if (-not (Test-ManifestOk (Join-Path $runDir $m))) { $done = $false } }
    if ($done) {
        Write-Host ("[pulado] {0} semente {1}: manifesto ok" -f $s.id, $s.seed)
        $summary += ("{0,-7} {1,-18} {2,-6} {3,-22} {4,7}" -f $s.stage, $s.id, $s.seed, "pulado (ja concluido)", "")
        continue
    }
    $log = Join-Path $logDir ("{0}_{1}_seed{2}.log" -f $stamp, $s.id, $s.seed)
    $start = Get-Date
    Write-Host ("[{0}] iniciando {1} semente {2}" -f $start.ToString("HH:mm:ss"), $s.id, $s.seed)
    # cmd /c evita que o PowerShell 5.1 transforme o stderr (tqdm) em erro.
    $cmdline = '{0} {1} {2} > "{3}" 2>&1' -f $py, $s.script, $s.args, $log
    cmd /c $cmdline
    $code = $LASTEXITCODE
    $end = Get-Date
    $dur = [math]::Round(($end - $start).TotalMinutes, 1)
    # O manifesto so passa a "ok" no fim do script, depois de tabelas e predicoes
    # gravadas. Se ele esta "ok" e o codigo de saida nao e zero, o Windows abortou
    # o processo ao fechar (liberacao da placa de video): a etapa esta concluida.
    $manOk = ($s.manifests.Count -gt 0)
    foreach ($m in $s.manifests) { if (-not (Test-ManifestOk (Join-Path $runDir $m))) { $manOk = $false } }
    $res = "ok"
    if ($s.manifests.Count -gt 0) {
        if (-not $manOk) { $res = "falhou" } elseif ($code -ne 0) { $res = "ok_aborto_ao_fechar" }
    } elseif ($code -ne 0) { $res = "falhou" }
    if ($res -eq "falhou") { $nFail += 1 }
    if ($res -eq "ok_aborto_ao_fechar") { $nAbort += 1 }
    Write-Host ("[{0}] {1} semente {2}: {3} (codigo {4}) em {5} min -> {6}" -f $end.ToString("HH:mm:ss"), $s.id, $s.seed, $res, $code, $dur, $log)
    $line = "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f $start.ToString("s"), $end.ToString("s"), $s.stage, $s.script, $s.args, $s.seed, $dur.ToString([cultureinfo]::InvariantCulture), $code, $res, ($s.manifests -join ";"), $log
    Add-Content -Encoding ASCII $chainCsv $line
    $summary += ("{0,-7} {1,-18} {2,-6} {3,-22} {4,7}" -f $s.stage, $s.id, $s.seed, ("{0} (codigo {1})" -f $res, $code), $dur)
}

# Registro em Markdown, a partir de cadeia.csv e dos manifestos.
cmd /c ('{0} scripts\34_aggregate_five_runs.py --run-root {1} --run-log-only' -f $py, $RunRoot)

$total = [math]::Round(((Get-Date) - $t0).TotalHours, 2)
$out = @("Cadeia $stamp - pasta $runDir - total $total h - etapas que falharam: $nFail - concluidas com o processo abortado ao fechar: $nAbort", "") + $summary
$out | Out-File -Encoding ASCII -FilePath (Join-Path $logDir ("{0}_RESUMO.txt" -f $stamp))
$out | ForEach-Object { Write-Host $_ }
exit $nFail
