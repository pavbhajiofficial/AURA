$port = New-Object System.IO.Ports.SerialPort 'COM7', 115200
$port.ReadTimeout = 1000
$port.DtrEnable = $true
$port.RtsEnable = $true
try {
    $port.Open()
    $start = Get-Date
    while (((Get-Date) - $start).TotalSeconds -lt 10) {
        try {
            $line = $port.ReadLine()
            if ($line) { Write-Output $line }
        } catch { }
    }
} finally {
    if ($port.IsOpen) { $port.Close() }
}
