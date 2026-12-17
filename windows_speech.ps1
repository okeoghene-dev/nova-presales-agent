# Run through local_voice.py. Read one JSON request from stdin. Never write audio to disk.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$voice = $null
$engine = $null
$catalog = $null
$stream = $null
function Read-NovaClip($recognizer, $audio, $format) {
    $audio.Position = 0
    if ($null -eq $format) {
        $recognizer.SetInputToWaveStream($audio)
    } else {
        $recognizer.SetInputToAudioStream($audio, $format)
    }
    try {
        $result = $recognizer.Recognize([TimeSpan]::FromSeconds(8))
        return [string]$result.Text
    } finally {
        $recognizer.SetInputToNull()
    }
}

function Compare-NovaSpeech($audio, $format) {
    $result = @{heard = (Read-NovaClip $engine $audio $format)}
    if ($null -ne $catalog) {
        $result.product = Read-NovaClip $catalog $audio $format
    }
    return $result
}

try {
    $request = [Console]::In.ReadToEnd() | ConvertFrom-Json
    Add-Type -AssemblyName System.Speech
    $answer = @{ok = $true}
    if ($request.action -in 'check', 'speak', 'sample') {
        $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $answer.voice = $voice.Voice.Name
    }
    if ($request.action -in 'check', 'listen') {
        $engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine
        $answer.recognizer = $engine.RecognizerInfo.Name
        $engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
        if ($request.product) {
            # This grammar always has a limited vocabulary. Its result is only a suggestion.
            $catalog = [System.Speech.Recognition.SpeechRecognitionEngine]::new($engine.RecognizerInfo)
            $builder = New-Object System.Speech.Recognition.GrammarBuilder
            $builder.Culture = $catalog.RecognizerInfo.Culture
            $choices = New-Object System.Speech.Recognition.Choices
            $choices.Add([string[]]@('Workflow Engine', 'Workflow', 'Analytics', 'Both', 'Both products',
                                     'Loomstack Analytics', 'Loomstack Workflow Engine'))
            $builder.Append($choices)
            $catalog.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
        }
    }
    switch ($request.action) {
        'sample' {
            $stream = New-Object System.IO.MemoryStream
            $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,
                [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
                [System.Speech.AudioFormat.AudioChannel]::Mono)
            $voice.SetOutputToAudioStream($stream, $format)
            $voice.Speak([string]$request.text)
            $voice.SetOutputToNull()
            $answer.pcm = [Convert]::ToBase64String($stream.ToArray())
        }
        'check' {
            $answer.results = @()
            foreach ($phrase in 'Analytics', 'Workflow Engine', 'Both', 'Track lead conversions', 'Next month') {
                $stream = New-Object System.IO.MemoryStream
                $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,
                    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
                    [System.Speech.AudioFormat.AudioChannel]::Mono)
                $voice.SetOutputToAudioStream($stream, $format)
                $voice.Speak($phrase)
                $voice.SetOutputToNull()
                $sample = Compare-NovaSpeech $stream $format
                $sample.expected = $phrase
                $answer.results += $sample
                $stream.Dispose()
                $stream = $null
            }
        }
        'speak' {
            $voice.SetOutputToDefaultAudioDevice()
            $voice.Speak([string]$request.text)
        }
        'listen' {
            $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,
                [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
                [System.Speech.AudioFormat.AudioChannel]::Mono)
            $stream = [System.IO.MemoryStream]::new([Convert]::FromBase64String($request.pcm))
            $answer += Compare-NovaSpeech $stream $format
        }
        default { throw 'Unknown speech operation' }
    }
    $answer | ConvertTo-Json -Compress -Depth 4
} catch {
    [Console]::Error.WriteLine('Windows desktop speech operation unavailable.')
    exit 1
} finally {
    if ($engine) { $engine.Dispose() }
    if ($catalog) { $catalog.Dispose() }
    if ($voice) { $voice.Dispose() }
    if ($stream) { $stream.Dispose() }
}
