param(
    [int]$ListenPort = 8765,
    [int]$TargetPort = 8768,
    [string]$LogFile = "C:\Users\wuwang\wsl_lan_proxy.log"
)
$ErrorActionPreference = "Stop"
Add-Type -TypeDefinition @"
using System;
using System.Net;
using System.Net.Sockets;
using System.Threading.Tasks;

public static class WslLanForwarder
{
    public static void Run(int listenPort, int targetPort)
    {
        var listener = new TcpListener(IPAddress.Any, listenPort);
        listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
        listener.Start();
        while (true)
        {
            TcpClient client = listener.AcceptTcpClient();
            Task.Run(() => Handle(client, targetPort));
        }
    }

    private static async Task Handle(TcpClient client, int targetPort)
    {
        using (client)
        using (var target = new TcpClient())
        {
            try
            {
                client.NoDelay = true;
                target.NoDelay = true;
                await target.ConnectAsync(IPAddress.Loopback, targetPort);
                NetworkStream clientStream = client.GetStream();
                NetworkStream targetStream = target.GetStream();
                Task up = clientStream.CopyToAsync(targetStream);
                Task down = targetStream.CopyToAsync(clientStream);
                await Task.WhenAny(up, down);
            }
            catch { }
        }
    }
}
"@
"[$(Get-Date -Format o)] starting 0.0.0.0:$ListenPort -> 127.0.0.1:$TargetPort" | Out-File -Append -Encoding utf8 $LogFile
try {
    [WslLanForwarder]::Run($ListenPort, $TargetPort)
} catch {
    "[$(Get-Date -Format o)] ERROR $($_.Exception.Message)" | Out-File -Append -Encoding utf8 $LogFile
    throw
}
