#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/wifi-module.h"
#include "ns3/energy-module.h"

using namespace ns3;

static uint64_t g_tx = 0, g_rx = 0;
static void RxCb(Ptr<Socket> s) { Ptr<Packet> p; while ((p = s->Recv())) { ++g_rx; } }
static void SendOne(Ptr<Socket> s, uint32_t size) { s->Send(Create<Packet>(size)); ++g_tx; }
static void Snap(Ptr<EnergySource> s, double* out)
{
    s->UpdateEnergySource();
    *out = s->GetInitialEnergy() - s->GetRemainingEnergy();
}

static std::vector<std::pair<double, double>> ReadPairs(const std::string& f)
{
    std::ifstream in(f);
    std::string line;
    std::vector<std::pair<double, double>> v;
    std::getline(in, line); // header
    while (std::getline(in, line))
    {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        double x, y;
        if (ss >> x >> y) { v.emplace_back(x, y); }
    }
    return v;
}

int main(int argc, char* argv[])
{
    std::string mode = "awake", traceFile, schedFile;
    double maxSec = 600, start = 10.0, eps = 0.001, guard = 0.003, perPkt = 0.0005, minSleep = 0.005;
    double V = 3.0, iTx = 0.232, iRx = 0.066, iIdle = 0.050, iSleep = 0.00012;
    uint32_t pktSize = 64;
    CommandLine cmd(__FILE__);
    cmd.AddValue("mode", "awake or sched", mode);
    cmd.AddValue("trace", "csv: arrival_s,deliver_s", traceFile);
    cmd.AddValue("sched", "csv: sleep_start_s,wake_s", schedFile);
    cmd.AddValue("maxSec", "trace seconds to replay", maxSec);
    cmd.Parse(argc, argv);

    auto trace = ReadPairs(traceFile);
    auto sched = ReadPairs(schedFile);

    Config::SetDefault("ns3::StaWifiMac::MaxMissedBeacons", UintegerValue(1000000000));
    Config::SetDefault("ns3::WifiMacQueue::MaxSize",
                       QueueSizeValue(QueueSize(QueueSizeUnit::PACKETS, 20000)));
    Config::SetDefault("ns3::WifiMacQueue::MaxDelay", TimeValue(Seconds(1000)));

    NodeContainer ap, sta;
    ap.Create(1);
    sta.Create(1);

    YansWifiChannelHelper channel = YansWifiChannelHelper::Default();
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211a);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue("OfdmRate24Mbps"),
                                 "ControlMode", StringValue("OfdmRate6Mbps"));
    WifiMacHelper mac;
    Ssid ssid("replay");
    mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid), "ActiveProbing", BooleanValue(false));
    NetDeviceContainer staDev = wifi.Install(phy, mac, sta);
    mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(ssid));
    NetDeviceContainer apDev = wifi.Install(phy, mac, ap);

    MobilityHelper mob;
    Ptr<ListPositionAllocator> pos = CreateObject<ListPositionAllocator>();
    pos->Add(Vector(0, 0, 0));
    pos->Add(Vector(5, 0, 0));
    mob.SetPositionAllocator(pos);
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(ap);
    mob.Install(sta);

    BasicEnergySourceHelper srcH;
    srcH.Set("BasicEnergySourceInitialEnergyJ", DoubleValue(1e9));
    srcH.Set("BasicEnergySupplyVoltageV", DoubleValue(V));
    EnergySourceContainer src = srcH.Install(sta);
    WifiRadioEnergyModelHelper radio;
    radio.Set("TxCurrentA", DoubleValue(iTx));
    radio.Set("RxCurrentA", DoubleValue(iRx));
    radio.Set("IdleCurrentA", DoubleValue(iIdle));
    radio.Set("CcaBusyCurrentA", DoubleValue(iIdle));
    radio.Set("SleepCurrentA", DoubleValue(iSleep));
    radio.Set("SwitchingCurrentA", DoubleValue(iIdle));
    radio.Install(staDev, src);

    PacketSocketHelper pkt;
    pkt.Install(ap);
    pkt.Install(sta);
    PacketSocketAddress sa;
    sa.SetSingleDevice(apDev.Get(0)->GetIfIndex());
    sa.SetPhysicalAddress(staDev.Get(0)->GetAddress());
    sa.SetProtocol(1);
    Ptr<Socket> tx = Socket::CreateSocket(ap.Get(0), TypeId::LookupByName("ns3::PacketSocketFactory"));
    tx->Bind();
    tx->Connect(sa);
    PacketSocketAddress ra;
    ra.SetSingleDevice(staDev.Get(0)->GetIfIndex());
    ra.SetProtocol(1);
    Ptr<Socket> rx = Socket::CreateSocket(sta.Get(0), TypeId::LookupByName("ns3::PacketSocketFactory"));
    rx->Bind(ra);
    rx->SetRecvCallback(MakeCallback(&RxCb));

    bool sch = (mode == "sched");
    std::vector<double> dtimes; // delivery times of the packets actually sent (non-decreasing)
    for (auto& r : trace)
    {
        double d = sch ? r.second : r.first;
        if (d >= maxSec) { continue; }
        Simulator::Schedule(Seconds(start + d + eps), &SendOne, tx, pktSize);
        dtimes.push_back(d);
    }

    Ptr<WifiPhy> phyP = DynamicCast<WifiNetDevice>(staDev.Get(0))->GetPhy();
    double sleepSec = 0;
    uint32_t nSleep = 0, skipped = 0;
    if (sch)
    {
        for (auto& sw : sched)
        {
            double S = sw.first, w = sw.second;
            if (w > maxSec) { break; }
            auto it = std::upper_bound(dtimes.begin(), dtimes.end(), S + 1e-9);
            size_t grp = 1;
            if (it != dtimes.begin())
            {
                double dl = *(it - 1);
                auto lo = std::lower_bound(dtimes.begin(), dtimes.end(), dl - 1e-9);
                grp = static_cast<size_t>(it - lo); // packets delivered together with the last one
            }
            double s0 = S + eps + guard + perPkt * grp;
            if (w - s0 < minSleep) { ++skipped; continue; }
            Simulator::Schedule(Seconds(start + s0), &WifiPhy::SetSleepMode, phyP);
            Simulator::Schedule(Seconds(start + w), &WifiPhy::ResumeFromSleep, phyP);
            sleepSec += (w - s0);
            ++nSleep;
        }
    }

    double e0 = 0, e1 = 0;
    Ptr<EnergySource> es = src.Get(0);
    Simulator::Schedule(Seconds(start), &Snap, es, &e0);
    Simulator::Schedule(Seconds(start + maxSec), &Snap, es, &e1);
    Simulator::Stop(Seconds(start + maxSec + 1.0));
    Simulator::Run();
    Simulator::Destroy();

    std::cout << std::setprecision(10) << "RESULT mode=" << mode
              << " windowEnergyJ=" << (e1 - e0) << " sent=" << g_tx << " delivered=" << g_rx
              << " sleeps=" << nSleep << " skippedShort=" << skipped << " sleepSeconds=" << sleepSec
              << " expectedSavedJ=" << V * (iIdle - iSleep) * sleepSec << std::endl;
    return 0;
}
