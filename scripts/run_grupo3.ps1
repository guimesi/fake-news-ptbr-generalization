# Grupo 3 das conferencias das limitacoes: cadeia retomavel, um processo por
# script e por semente. Mesmo funcionamento de run_cinco_execucoes.ps1.
#
# Cada etapa grava um manifesto na pasta da semente; a cadeia pula o que ja
# tem manifesto com estado "ok" e NAO para se uma etapa falhar. Cada etapa
# tem um log proprio em outputs\logs\<RunRoot>\ e uma linha em
# outputs\metrics\<RunRoot>\cadeia.csv. Nada das cinco execucoes e alterado:
# a pasta cinco_execucoes so e lida (classificadores treinados e predicoes).
#
# Uso (da raiz do repositorio):
#   powershell -ExecutionPolicy Bypass -File scripts\run_grupo3.ps1 -DryRun
#       mostra o que rodaria, sem rodar
#   powershell -ExecutionPolicy Bypass -File scripts\run_grupo3.ps1 -Stage ENSAIO
#       ensaio (GPU, cerca de 2 h): os tres scripts com a semente 42, do mais
#       curto ao mais longo, e as tres agregacoes so com ela. O resultado fica
#       e a cadeia inteira pula a semente 42 depois.
#   powershell -ExecutionPolicy Bypass -File scripts\run_grupo3.ps1
#       tudo, retomavel: TEXTO, XAI, REMOCAO, AGG
#   ... -Stage XAI,AGG        so alguns blocos
#   ... -Seeds 42,7           so algumas sementes
#
# Blocos:
#   TEXTO    script 39: BERTimbau ajustado com o texto original
#   XAI      script 21: cem noticias e teste de retirada das palavras apontadas,
#            no BERTimbau ajustado ja treinado de cada semente
#   REMOCAO  script 37: as tres retiradas juntas e o comprimento igualado
#   AGG      agregacoes em CPU (scripts 39, 40 e 37)
#
# A cadeia nao comeca com codigo alterado fora do commit (use -AllowDirty para
# ensaios descartaveis). Codigo de saida: numero de etapas que falharam.
#
# Resultado de cada etapa: "ok"; "falhou" (manifesto sem estado "ok"); ou
# "ok_aborto_ao_fechar" (manifesto "ok" e codigo de saida diferente de zero: o
# script gravou tudo e o Windows abortou o processo no encerramento, caso
# conhecido com CUDA; a etapa esta concluida e nao conta como falha).
# (Arquivo mantido em ASCII puro: o PowerShell 5.1 le .ps1 sem BOM em cp1252.)

param(
    [string[]]$Seeds = @("42", "7", "2024", "123", "999"),
    [string[]]$Stage = @("TEXTO", "XAI", "REMOCAO", "AGG"),
    [string]$RunRoot = "cinco_execucoes_grupo3",
    [string]$ReferenceRoot = "cinco_execucoes",
    [string]$Targets = "configs\xai_targets_100.csv",
    [switch]$AllowDirty,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py = "python"
if (Test-Path ".venv\Scripts\python.exe") { $py = ".venv\Scripts\python.exe" }
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path "outputs\metrics" $RunRoot
$logDir = Join-Path "outputs\logs" $RunRoot
$chainCsv = Join-Path $runDir "cadeia.csv"
$planSeeds = @(42, 7, 2024, 123, 999)
$knownStages = @("ENSAIO", "TEXTO", "XAI", "REMOCAO", "AGG")
$seedList = @()
foreach ($tok in @($Seeds | ForEach-Object { $_ -split "[,;\s]+" } | Where-Object { $_ -ne "" })) {
    $n = 0
    if (-not [int]::TryParse($tok, [ref]$n)) {
        Write-Host ("Semente invalida: '{0}'. A cadeia nao comeca." -f $tok)
        exit 2
    }
    if (-not ($planSeeds -contains $n)) {
        Write-Host ("Semente {0} fora do plano ({1}). A cadeia nao comeca." -f $n, ($planSeeds -join ", "))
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

if (-not $AllowDirty -and -not $DryRun) {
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
function Add-Text([string]$stage, [int]$seed) {
    Add-SeedStep $stage "39" "scripts\39_bert_ft_original_text.py" "" $seed @("39_bert_ft_original_text")
}
function Add-Xai([string]$stage, [int]$seed) {
    # O classificador explicado e o BERTimbau ajustado que as cinco execucoes ja treinaram.
    $ckpt = "outputs\models\{0}\bertimbau_ft_clean_seed{1}.pt" -f $ReferenceRoot, $seed
    $extra = "--checkpoint {0} --targets-from {1} --deletion-test" -f $ckpt, $Targets
    Add-SeedStep $stage "21" "scripts\21_xai_triangulation.py" $extra $seed @("21_xai_triangulation")
}
function Add-Removal([string]$stage, [int]$seed) {
    Add-SeedStep $stage "37" "scripts\37_joint_removal_and_length.py" "" $seed @("37_joint_removal_and_length")
}
function Add-Aggregations([string]$stage, [string]$seedsArg, [string]$label, [string]$extra40) {
    $a39 = "--aggregate --run-root {0} --reference-root {1} --seeds {2}" -f $RunRoot, $ReferenceRoot, $seedsArg
    $a40 = ("--aggregate --run-root {0} --targets {1} --seeds {2} {3}" -f $RunRoot, $Targets, $seedsArg, $extra40).Trim()
    $a37 = "--aggregate --run-root {0} --reference-root {1} --seeds {2}" -f $RunRoot, $ReferenceRoot, $seedsArg
    Add-Step $stage "39-agg" "scripts\39_bert_ft_original_text.py" $a39 $label @()
    Add-Step $stage "40-agg" "scripts\40_xai_hundred.py" $a40 $label @()
    Add-Step $stage "37-agg" "scripts\37_joint_removal_and_length.py" $a37 $label @()
}

if ($stages -contains "ENSAIO") {
    Add-Text "ENSAIO" 42
    Add-Xai "ENSAIO" 42
    Add-Removal "ENSAIO" 42
    Add-Aggregations "ENSAIO" "42" "42" "--allow-incomplete"
}
if ($stages -contains "TEXTO") { foreach ($s in $seedList) { Add-Text "TEXTO" $s } }
if ($stages -contains "XAI") { foreach ($s in $seedList) { Add-Xai "XAI" $s } }
if ($stages -contains "REMOCAO") { foreach ($s in $seedList) { Add-Removal "REMOCAO" $s } }
if ($stages -contains "AGG") { Add-Aggregations "AGG" ($seedList -join " ") "todas" "" }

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

if (-not (Test-Path $Targets)) {
    Write-Host ("Lista de noticias nao encontrada: {0}. A cadeia nao comeca." -f $Targets)
    exit 2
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
        $summary += ("{0,-8} {1,-8} {2,-6} {3,-28} {4,7}" -f $s.stage, $s.id, $s.seed, "pulado (ja concluido)", "")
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
    $summary += ("{0,-8} {1,-8} {2,-6} {3,-28} {4,7}" -f $s.stage, $s.id, $s.seed, ("{0} (codigo {1})" -f $res, $code), $dur)
}

$total = [math]::Round(((Get-Date) - $t0).TotalHours, 2)
$out = @("Cadeia $stamp - pasta $runDir - total $total h - etapas que falharam: $nFail - concluidas com o processo abortado ao fechar: $nAbort", "") + $summary
$out | Out-File -Encoding ASCII -FilePath (Join-Path $logDir ("{0}_RESUMO.txt" -f $stamp))
$out | ForEach-Object { Write-Host $_ }
exit $nFail
