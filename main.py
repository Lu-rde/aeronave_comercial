from output import ejecutar_output
from dashboard_gui import ejecutar_dashboard

ejecutar = input("¿Qué desea ejecutar?" + "\n" "Output de Telemetría" + "\n" "Dashboard de Telemetría" + "\n" "Ambos" + "\n" ": ")

if ejecutar.lower() == "output de telemetría" or ejecutar.lower() == "output":
    ejecutar_output()
    respuesta = input("¿Desea ejecutar el Dashboard de Telemetría? (Si/No): ")
    if respuesta.lower() == "si":
        ejecutar_dashboard()
    else:
        print("Ejecución finalizada. Gracias por usar el programa.")

if ejecutar.lower() == "dashboard de telemetría" or ejecutar.lower() == "dashboard":
    ejecutar_dashboard()

elif ejecutar.lower() == "ambos":
    ejecutar_output()    
    ejecutar_dashboard()

