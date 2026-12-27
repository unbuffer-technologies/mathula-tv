# Build an image with Cloud Build and create/replace a Cloud Run JOB with one L4 GPU from YAML marked launch-stage BETA (GPU jobs need it; this PC's gcloud has no `beta` component and cannot install one).
# Used by translategemma_train_job\deploy.ps1 and translategemma_zeroshot_job\deploy.ps1.  Returns after the job exists; the caller executes it.
param([Parameter(Mandatory)][string]$Project, [Parameter(Mandatory)][string]$Region, [Parameter(Mandatory)][string]$Job, [Parameter(Mandatory)][string]$Stage,
      [Parameter(Mandatory)][hashtable]$Env, [string]$Memory = "16Gi", [string]$Cpu = "4", [int]$TimeoutSeconds = 21600, [bool]$Token = $true, [switch]$Rebuild, [string]$Entry = "")
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com --project $Project
$Repo = "cloud-run-source-deploy"
gcloud artifacts repositories describe $Repo --project $Project --location $Region 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { gcloud artifacts repositories create $Repo --project $Project --location $Region --repository-format docker }
$Image = "$Region-docker.pkg.dev/$Project/$Repo/${Job}:latest"
# Reuse the image when it is already there and -Rebuild is not given (several `builds submit` at once hit Cloud Build's request-rate limit); otherwise build asynchronously and poll gently.
gcloud artifacts docker images describe $Image --project $Project 2>$null | Out-Null
$HaveImage = ($LASTEXITCODE -eq 0)
if ($HaveImage -and -not $Rebuild) {
  Write-Output "using the existing image $Image"
} else {
  $BuildId = (gcloud builds submit $Stage --tag $Image --project $Project --region $Region --async --format="value(id)" 2>$null | Select-Object -Last 1)
  if (-not $BuildId) { throw "could not start the image build" }
  Write-Output "building $BuildId"
  for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 30
    $Status = (gcloud builds describe $BuildId --project $Project --region $Region --format="value(status)" 2>$null)
    if ($Status -eq "SUCCESS") { break }
    if ($Status -in @("FAILURE", "CANCELLED", "TIMEOUT", "INTERNAL_ERROR", "EXPIRED")) { throw "image build $Status ($BuildId)" }
  }
  if ($Status -ne "SUCCESS") { throw "image build did not finish in 45 minutes ($BuildId)" }
}

$EnvYaml = ($Env.GetEnumerator() | ForEach-Object { "            - name: $($_.Key)`n              value: `"$($_.Value)`"" }) -join "`n"
if ($Token) { $EnvYaml += "`n            - name: HF_TOKEN`n              valueFrom:`n                secretKeyRef:`n                  key: latest`n                  name: hf-token" }
$EntryYaml = if ($Entry) { "            command:`n            - python`n            args:`n            - $Entry`n" } else { "" }
$Yaml = @"
apiVersion: run.googleapis.com/v1
kind: Job
metadata:
  name: $Job
  annotations:
    run.googleapis.com/launch-stage: BETA
spec:
  template:
    metadata:
      annotations:
        run.googleapis.com/gpu-zonal-redundancy-disabled: "true"
    spec:
      parallelism: 1
      taskCount: 1
      template:
        spec:
          maxRetries: 0
          timeoutSeconds: "$TimeoutSeconds"
          containers:
          - image: $Image
$EntryYaml            env:
$EnvYaml
            resources:
              limits:
                cpu: "$Cpu"
                memory: $Memory
                nvidia.com/gpu: "1"
          nodeSelector:
            run.googleapis.com/accelerator: nvidia-l4
"@
$File = Join-Path $env:TEMP "$Job.job.yaml"
[System.IO.File]::WriteAllText($File, $Yaml, (New-Object System.Text.UTF8Encoding($false)))
gcloud run jobs replace $File --project $Project --region $Region
if ($LASTEXITCODE -ne 0) { throw "job create failed" }
