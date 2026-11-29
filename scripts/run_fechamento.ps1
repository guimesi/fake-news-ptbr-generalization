# Fechamento experimental: executa em sequencia os scripts 19, 27, 20, 17 e 21, com um log por etapa e um resumo final.
# Roda 19 -> 27 -> 20 -> 17 -> 21 em sequencia, um log por etapa em outputs/logs/,
# e NAO para se uma etapa falhar (o 21 depende do checkpoint salvo pelo 20).
#
# Uso (da raiz do repositorio, com o venv ativado):
#   powershell -ExecutionPolicy Bypass -File scripts\run_fechamento.ps1
#
# Ao final imprime o resumo com o codigo de saida de cada etapa e grava
# outputs/logs/fechamento_<carimbo>_RESUMO.txt.
# (Arquivo mantido em ASCII puro: o PowerShell 5.1 le .ps1 sem BOM em cp1252.)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = "outputs\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

$steps = @(
    @{ id = "19"; cmd = "scripts\19_freeze_artifacts.py";        desc = "congelamento dos insumos (CPU)" },
    @{ id = "27"; cmd = "scripts\27_extrativa_clean_eval.py";    desc = "Extrativa: fatias limpas, 3 modelos (GPU)" },
    @{ id = "20"; cmd = "scripts\20_bert_ft_clean_multiseed.py"; desc = "BERT FT multi-semente + linha direta + checkpoint (GPU)" },
    @{ id = "17"; cmd = "scripts\17_cross_dataset_inverse.py";   desc = "direcao inversa com in-domain do Fake.br (GPU)" },
    @{ id = "21"; cmd = "scripts\21_xai_triangulation.py";       desc = "triangulacao XAI (GPU; precisa do checkpoint do 20)" }
)

$summary = @()
$t0 = Get-Date
foreach ($s in $steps) {
    $log = Join-Path $logDir ("fechamento_{0}_{1}.log" -f $stamp, $s.id)
    $start = Get-Date
    Write-Host ("[{0}] iniciando {1}: {2}" -f $start.ToString("HH:mm:ss"), $s.id, $s.desc)
    # cmd /c evita que o PowerShell 5.1 transforme o stderr (tqdm) em erro.
    $cmdline = 'python {0} > "{1}" 2>&1' -f $s.cmd, $log
    cmd /c $cmdline
    $code = $LASTEXITCODE
    $dur = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    if ($code -eq 0) { $status = "OK" } else { $status = "FALHOU (exit $code)" }
    Write-Host ("[{0}] {1} {2} em {3} min -> {4}" -f (Get-Date).ToString("HH:mm:ss"), $s.id, $status, $dur, $log)
    $summary += ("{0,-3} {1,-18} {2,6} min  {3}" -f $s.id, $status, $dur, $s.cmd)
}

$total = [math]::Round(((Get-Date) - $t0).TotalHours, 2)
$out = @("Fechamento $stamp - total $total h", "") + $summary
$out | Tee-Object -FilePath (Join-Path $logDir ("fechamento_{0}_RESUMO.txt" -f $stamp))
Write-Host ""
Write-Host "Lembrete: 'git add outputs/freeze' e o commit do congelamento ficam para a analise do dia seguinte."
