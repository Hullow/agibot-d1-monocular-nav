# UTM network setup for device Wi-Fi and iPhone 4G

Updated 5 December 2026 · MacBook Pro (Apple Silicon) · Ubuntu Server in UTM

| Traffic | Path |
| --- | --- |
| Internet | Ubuntu → UTM Shared Network / NAT → Mac → iPhone USB tether → 4G |
| Device | Ubuntu → UTM Bridged adapter → Mac Wi-Fi → device’s local IP |

## 1. Connect the Mac

1. Join the device’s Wi-Fi from the Mac.
2. On the iPhone, enable mobile data and **Settings → Personal Hotspot → Allow Others to Join**. Connect the iPhone to the Mac with a USB data cable and tap **Trust** if prompted.
3. On the Mac, open **System Settings → Network**. Check that **iPhone USB** is connected. In the **⋯ → Set Service Order** menu, drag **iPhone USB** above **Wi-Fi**. If USB tethering goes idle, check **iPhone USB → Details → Disable Unless Needed**.
4. With both links connected, run these on the Mac. The first should show the USB interface and the second should return HTTP headers.

   ```sh
   route -n get 1.1.1.1
   curl -4 -I --max-time 5 https://1.1.1.1
   ```

## 2. Give UTM two adapters

Shut down Ubuntu and open the VM’s settings. Keep or add a **Bridged** network adapter bound to the Mac’s **Wi-Fi** interface. Add a second adapter using **Shared Network**, or the same NAT mode that previously gave the VM internet access. Note the MAC addresses UTM shows for both adapters.

Boot Ubuntu and run `ip -br link` and `ip -br addr`. Match the Linux interface names to the MAC addresses in UTM. Both cards usually appear as Ethernet interfaces inside Ubuntu.

## 3. Set up Ubuntu networking

Open the existing YAML in `/etc/netplan/` and update the interface entries under `network → ethernets`. This example assumes `enp0s2` is NAT and `enp0s1` is bridged. Substitute the names you matched above.

```yaml
network:
  version: 2
  ethernets:
    enp0s2:
      dhcp4: true
    enp0s1:
      dhcp4: true
      optional: true
      dhcp4-overrides:
        use-routes: false
        use-dns: false
```

This example assumes the device Wi-Fi provides DHCP and Ubuntu Server uses its usual `networkd` renderer. The NAT adapter gets the default route and DNS. The bridged adapter keeps its address and directly connected subnet route. If the device network has no DHCP, set `dhcp4: false` on the bridge and give it an unused static address with the device subnet’s prefix, without a default gateway. For example, if the device is at `192.168.4.1/24`, use `addresses: [192.168.4.20/24]` if that address is free.

From the UTM console, run `sudo netplan try` and confirm after checking the routes. Preserve any other network settings the VM needs.

## 4. Verify both paths

Run inside Ubuntu. Replace `192.168.4.1` with the device’s actual IP.

```sh
ip -br -4 addr
ip -4 route
ip -4 route get 1.1.1.1
ip -4 route get 192.168.4.1
curl -4 -I --max-time 5 https://1.1.1.1
getent ahostsv4 example.com
```

- Internet lookup should show `via <virtual gateway> dev <NAT adapter>`.
- Device lookup should show `dev <bridged adapter>`. For a device on the same subnet, it should have no `via` gateway. Verify by connecting with the device’s usual app or protocol.
- `ip route get` shows the path Linux would pick. The two last commands test IPv4 internet reachability and name resolution.

## What happened last time

The Mac’s IPv4 curl worked. Ubuntu showed `enp0s1 UP` with only a link-local IPv6 address (`fe80::…`) and `enp0s2 DOWN`. Neither adapter had IPv4. The next step was to identify the NAT adapter by MAC and enable DHCP on it. The adapter mapping and the result of that change were unconfirmed.

If the NAT adapter has an IPv4 address and the VM selects it but IPv4 curl still fails, test UTM with only the NAT adapter and keep both Mac connections active. If the IP-based curl works but hostname resolution fails, inspect `resolvectl status`.

If UTM shows **Display output is not active**, open its serial console. If needed, stop the VM, add **New → Serial → Built-in Terminal** in UTM, then boot and use the serial window.
